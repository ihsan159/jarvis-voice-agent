# JARVIS architecture

## Overview

```
 mic ──► Recorder ──► STTProvider ──► Agent loop ◄──► LLMProvider (Claude)
 (push-to-talk)      (Faster-Whisper)     │   ▲
                                          ▼   │ tool results
                                     ToolRegistry ── memory / PDF / system tools
                                          │            (confirm gate for computer actions)
                                          ▼
 speaker ◄── play ◄── TTSProvider (Piper) ◄── reply text
                                          │
                                     MemoryStore (SQLite)
```

Front ends share the same core:

| Front end | Entry point | Notes |
|---|---|---|
| Voice CLI | `python -m jarvis` | full feature set, confirms computer actions in the console |
| FastAPI | `uvicorn jarvis.api.server:app` | `/chat`, `/transcribe`, `/speak`, `/memory/facts` |
| Streamlit | `streamlit run ui/streamlit_app.py` | chat + browser mic, talks to FastAPI |

## Modules

| Path | Responsibility |
|---|---|
| `jarvis/config.py` | `Settings` from `.env` (python-dotenv) |
| `jarvis/providers/base.py` | `STTProvider`, `TTSProvider`, `LLMProvider` interfaces and neutral types (`ToolSpec`, `ToolCall`, `ToolResult`, `LLMResponse`) |
| `jarvis/providers/registry.py` | name → factory tables; add an engine here and select it in `.env` |
| `jarvis/providers/llm_claude.py` | Claude via the official `anthropic` SDK: effort control, prompt caching, server-side web search, refusal fallbacks |
| `jarvis/providers/stt_faster_whisper.py` | local speech recognition with VAD |
| `jarvis/providers/tts_piper.py` | local neural TTS |
| `jarvis/agent/loop.py` | the agent loop: call LLM, run tools, feed results back, stop on final answer / refusal / step limit |
| `jarvis/tools/` | `Tool` + `ToolRegistry`; memory, PDF (PyMuPDF) and system tools |
| `jarvis/memory/store.py` | SQLite: conversations, messages, facts |
| `jarvis/audio/io.py` | `sounddevice` push-to-talk capture and playback |
| `jarvis/audio/mic.py`, `jarvis/audio/vad.py` | continuous mic frames; voice activity detection and utterance segmentation |
| `jarvis/voice/wake.py` | wake-word engines (openWakeWord frame detector, keyword fallback) |
| `jarvis/voice/speaker.py` | sentence splitter + background TTS/playback queue with stop (barge-in) |
| `jarvis/voice/session.py` | the hands-free conversation loop (wake / vad / ptt modes) |

## Key design decisions

- **Provider interfaces own the message format.** The agent never builds
  Anthropic-shaped dicts; it calls `llm.user_message()`, `llm.tool_results_message()`
  and appends `LLMResponse.native_message` unchanged. Swapping Claude for another
  LLM means writing one class.
- **History is append-only within a session.** Assistant turns (including thinking
  and web-search blocks) go back to the API exactly as received, which keeps
  prompt caching and Claude's preserved thinking working.
- **Memory across sessions** is injected as a `<memory>` preamble on the first user
  message (saved facts + tail of the last conversation), so the system prompt stays
  static and cacheable. The model can also call `recall_memory` on demand.
- **Safety gate for computer control.** A tool with `requires_confirmation=True`
  never runs unless the `confirm` callback returns `True`. The default callback denies,
  the API uses the default, and the CLI asks you (spoken + typed y/N). Apps are
  launched only from an allowlist, and URLs must be http(s).
- **Voice-first latency.** `effort=low` by default, short spoken answers, local
  STT/TTS, and the model choice is one `.env` line.

## Phased build plan

| Phase | Scope | Status |
|---|---|---|
| 1. MVP | push-to-talk → Faster-Whisper → Claude → Piper; agent loop with tools; SQLite memory; PDF tools; web search; confirmed app/URL launch; FastAPI + Streamlit; Gemini as a free alternative brain; pytest | **done** |
| 2. Natural conversation | "Hey Jarvis" wake word (openWakeWord, falls back to spotting "Jarvis" in transcripts), energy-based voice activity detection with an adaptive noise floor, follow-up window without the wake word, streaming LLM output into sentence-by-sentence TTS, optional barge-in | **done** |
| 3. Safer, richer actions | confirmation flow over the API (pending-action IDs + `/confirm`), file management in a sandbox folder, calendar/email via MCP connectors, clipboard, screenshots + vision | |
| 4. Smarter memory & docs | embeddings + vector search over memory and PDFs (sqlite-vec), automatic fact extraction, conversation summaries | |
| 5. Polish | system tray app, hotkey push-to-talk, settings UI, structured logging/tracing, Docker image for the API, GitHub Actions CI | |
