# JARVIS – personal AI voice agent

![JARVIS: wake word, speech-to-text, LLM agent with tools, text-to-speech](docs/images/banner.png)

JARVIS is a hands-free AI voice assistant for Windows, written in Python. It runs
quietly in the background, wakes up when you say **"Hey Jarvis"**, understands
you with a local speech model, thinks with an LLM agent that can call tools, and
answers out loud with a local neural voice, usually in about 3 seconds.

It is built as an AI-engineering portfolio project: voice AI, LLM integration,
an agent loop with tool calling, persistent memory, document reading and safe
computer automation, with every engine behind a swappable interface and a
79-test suite.

**Contents:** [Features](#features) · [Demo](#demo) · [Architecture](#architecture) ·
[Tech stack](#tech-stack) · [Installation](#installation) · [Usage](#usage) ·
[Configuration](#configuration) · [Testing](#testing) · [Roadmap](#roadmap)

---

## Features

**Natural conversation**
- "Hey Jarvis" wake word ([openWakeWord](https://github.com/dscripka/openWakeWord)), with a no-install fallback that spots "Jarvis" in the transcript
- Say the question in one breath ("Hey Jarvis, what's the capital of France?") or wait for "Yes?"
- Voice activity detection with an adaptive noise floor, so no buttons
- Follow-up questions for a few seconds without repeating the wake word
- Streams the LLM reply into speech sentence by sentence, so it starts talking early
- Optional barge-in: talk over JARVIS to interrupt it
- Always-on background mode that starts with Windows, like Siri

**Brain and tools**
- Custom agent loop with tool calling (no framework), max-step guard, tool errors fed back to the model
- Swappable LLM providers: **Google Gemini** (free tier) or **Anthropic Claude**
- Resilience: retries busy servers, falls back to backup models, recovers from mid-stream failures
- Claude extras: built-in web search, prompt caching, effort control, refusal fallbacks

**Memory** (SQLite)
- Remembers facts you tell it ("remember that I prefer metric units") across restarts
- Searches past conversations; forgets on request
- Recent context is injected at the start of each session

**Documents** (PyMuPDF)
- Lists, reads and summarises PDFs in `data/docs/`, in page ranges for long files
- Finds the pages that mention a phrase

**Computer actions, safely**
- Opens approved apps (allowlist) and http(s) web pages
- Every action needs an explicit **spoken "yes"**; unclear or hesitant answers count as no
- Time, date and system info

**Other front ends**
- Typing mode (`--text`)
- FastAPI backend: `/chat`, `/transcribe`, `/speak`, `/memory/facts`
- Streamlit web chat with a browser mic

## Demo

### Video (54 s, real voice session)

[![JARVIS demo: click to play the video](docs/media/demo-still.png)](docs/media/jarvis-demo.mp4)

*Click the picture to play [the video](docs/media/jarvis-demo.mp4).* JARVIS runs hidden in the background
and the conversation scrolls in the `watch_jarvis` log window. It shows:

- **Wake word and follow-ups:** "Hey Jarvis" wakes it, and follow-up questions need no wake word.
- **Memory:** asked the capital of India a second time, it replies *"As I mentioned just a moment ago…"*.
  Asked "What's my name?", it answers from saved memory and asks *"Did you test my memory, sir?"*
- **Writing help:** it drafts a short LinkedIn post on request.

### Sample transcript

A real session on a Windows 11 laptop (CPU only, free Gemini model):

```text
[wake word]
you>    What is the capital of France?
jarvis> That would be Paris, sir.                          (3.3 s after I stopped talking)
you>    And what about Germany?                            (follow-up, no wake word)
jarvis> The capital of Germany is Berlin, sir.             (3.5 s)
[wake word]
you>    Open notepad.
jarvis> Shall I launch the application 'notepad'? Please say yes or no.
you>    Yes.
  [tool] open_application
jarvis> Right away. I have opened Notepad for you.
```

Measured on the same laptop:

| Step | Time |
|---|---|
| Wake word detected → "Yes?" | 0.1–0.6 s |
| End of speech detected | ~0.8 s |
| Speech-to-text (one sentence, CPU) | ~1 s |
| First words from Gemini (streaming) | ~0.9 s |
| Question → first spoken word | ~3.3 s |


## Architecture

```mermaid
flowchart LR
    Mic[Microphone] --> VAD[Voice activity detection]
    VAD --> Wake[Wake word<br/>openWakeWord]
    Wake --> STT[STTProvider<br/>Faster-Whisper]
    STT --> Agent[Agent loop]
    Agent <--> LLM[LLMProvider<br/>Gemini / Claude]
    Agent <--> Tools[ToolRegistry<br/>memory · PDF · system]
    Tools --> Confirm{Spoken<br/>yes / no}
    Tools <--> DB[(SQLite memory)]
    Agent -- streamed text --> Speaker[Sentence queue]
    Speaker --> TTS[TTSProvider<br/>Piper] --> Out[Speakers]
```

```
jarvis/
├── config.py                 Settings from .env
├── app.py                    Composition root: builds the agent and tools
├── cli.py                    Voice / text / background entry point
├── background.py             Hidden always-on mode, single instance, log file
├── agent/loop.py             Agent loop: LLM ↔ tools, confirmations, streaming
├── providers/                Swappable engines behind interfaces
│   ├── base.py               STTProvider, LLMProvider, TTSProvider + neutral types
│   ├── registry.py           name → factory (select engines in .env)
│   ├── llm_claude.py         Anthropic Claude
│   ├── llm_gemini.py         Google Gemini (retries, backup models, streaming)
│   ├── stt_faster_whisper.py
│   └── tts_piper.py
├── voice/                    Hands-free conversation
│   ├── session.py            wake / vad / ptt modes, follow-ups, barge-in, voice yes/no
│   ├── wake.py               openWakeWord + keyword fallback
│   └── speaker.py            sentence splitter + background speech queue
├── audio/                    mic stream, VAD, playback
├── tools/                    memory, PDF and system tools
├── memory/store.py           SQLite store
└── api/server.py             FastAPI backend
ui/streamlit_app.py           Streamlit front end
tests/                        pytest suite (fakes for LLM, mic and voice)
```

Key design decisions:
- **Providers own the message format.** The agent never builds vendor-specific
  messages, so adding a model or voice is one class plus one registry line.
- **Append-only history.** Model replies go back exactly as received, which keeps
  prompt caching and thinking signatures valid.
- **Safety gate.** Tools that change the computer can't run without a yes; the API
  denies them by default.
- **Latency first.** Local speech in and out, streamed LLM output, and speech that
  starts after the first sentence.

More detail in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Wake word | openWakeWord ("hey_jarvis" model, ONNX) |
| Speech-to-text | Faster-Whisper (local, CPU or CUDA) |
| Brain | Google Gemini (`google-genai`) or Anthropic Claude (`anthropic`) |
| Agent | Custom Python agent loop with tool calling |
| Text-to-speech | Piper (local neural voice, `en_GB-alan-medium`) |
| Audio I/O | sounddevice (PortAudio) |
| Memory | SQLite |
| Documents | PyMuPDF |
| Backend / UI | FastAPI, Streamlit |
| Config | python-dotenv |
| Testing | pytest |

## Installation

Requires Windows 11 (macOS/Linux work for text mode and the API), Python 3.10–3.13
64-bit, a microphone and speakers.

```powershell
git clone https://github.com/ihsan159/jarvis-voice-agent
cd jarvis-voice-agent
py -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
copy .env.example .env
python -m piper_tts.download_voices en_GB-alan-medium --download-dir voices
```

Then pick a brain in `.env`:

- **Free:** get a key at https://aistudio.google.com/apikey and set
  `GEMINI_API_KEY=...` and `JARVIS_LLM_PROVIDER=gemini`.
- **Claude:** set `ANTHROPIC_API_KEY=...` (from https://console.anthropic.com, needs
  API credit) and `JARVIS_LLM_PROVIDER=claude`.

The first voice run downloads the Whisper model (~150 MB). Speech recognition
runs on the CPU by default; with an NVIDIA GPU and CUDA 12 installed you can set
`JARVIS_WHISPER_DEVICE=cuda`.

## Usage

| What | How |
|---|---|
| Hands-free voice | double-click `start_jarvis.bat`, or `python -m jarvis` |
| Always listening (no wake word) | `python -m jarvis --mode vad` |
| Push-to-talk | `python -m jarvis --mode ptt` |
| Type instead of talk | `start_jarvis_text.bat`, or `python -m jarvis --text` |
| Interrupt by talking | add `--barge-in` (best with headphones) |
| Always on, like Siri | double-click `install_autostart.bat` once |
| Watch the background conversation | `watch_jarvis.bat` (log in `data/jarvis.log`) |
| Stop the background JARVIS | say "Hey Jarvis, shut down" or run `stop_jarvis.bat` |
| Don't start with Windows | `uninstall_autostart.bat` |
| Web UI | `uvicorn jarvis.api.server:app` then `streamlit run ui/streamlit_app.py` |

Things to say:
- "Hey Jarvis, what time is it?" then "And the date?"
- "Hey Jarvis, remember that my favourite colour is blue."
- "Hey Jarvis, summarise chapter two of thesis.pdf." (PDFs go in `data/docs/`)
- "Hey Jarvis, open calculator." → answer "yes"

Microphone tips: `python -m jarvis --list-devices` lists devices; allow desktop
apps under Windows Settings → Privacy & security → Microphone. In a noisy room
raise `JARVIS_VAD_MIN_RMS` (e.g. 0.03); if it cuts you off, raise `JARVIS_SILENCE_MS`.

## Configuration

Everything lives in `.env` (see [.env.example](.env.example) for all options).

| Variable | Default | Meaning |
|---|---|---|
| `JARVIS_LLM_PROVIDER` | `claude` | `claude` or `gemini` |
| `JARVIS_GEMINI_MODEL` | `gemini-flash-lite-latest` | main Gemini model; backups in `JARVIS_GEMINI_FALLBACK_MODELS` |
| `JARVIS_LLM_MODEL` | `claude-opus-5-5` | Claude model (`claude-sonnet-5-5` is faster and cheaper) |
| `JARVIS_LLM_EFFORT` | `low` | Claude thinking effort |
| `JARVIS_WEB_SEARCH` | `true` | Claude's web search tool |
| `JARVIS_LISTEN_MODE` | `wake` | `wake`, `vad` or `ptt` |
| `JARVIS_WAKE_ENGINE` | `auto` | `openwakeword`, `keyword` or `auto` |
| `JARVIS_FOLLOWUP_S` | `6` | seconds for a follow-up without the wake word |
| `JARVIS_BARGE_IN` | `false` | interrupt JARVIS by talking |
| `JARVIS_WHISPER_MODEL` | `base.en` | bigger is more accurate but slower |
| `JARVIS_WHISPER_DEVICE` | `cpu` | `cpu` or `cuda` |
| `JARVIS_PIPER_VOICE` | `voices/en_GB-alan-medium.onnx` | any Piper voice |
| `JARVIS_APP_ALLOWLIST` | notepad, calculator, explorer, vscode | apps JARVIS may launch |

To add an engine, implement `STTProvider`, `TTSProvider` or `LLMProvider` from
`jarvis/providers/base.py`, register it in `jarvis/providers/registry.py`, and
select it with `JARVIS_*_PROVIDER`.

## Testing

```powershell
pytest
```

79 tests cover the agent loop, both LLM providers, tools, memory, the API, voice
activity detection, wake-word handling, the speech queue, spoken confirmations
and background mode. They use scripted fakes, so no API key, microphone or model
download is needed.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1. Core assistant | voice loop, agent with tools, SQLite memory, PDFs, FastAPI + Streamlit, Gemini/Claude, tests | ✅ done |
| 2. Natural conversation | wake word, VAD, follow-ups, streamed speech, barge-in, spoken confirmations, always-on mode | ✅ done |
| 3. Richer actions | web search for Gemini, reminders and alarms, file management in a sandbox folder, calendar and email, confirmation flow over the API | next |
| 4. Smarter memory | embeddings and vector search over memory and PDFs, automatic fact extraction, conversation summaries | planned |
| 5. Polish | tray icon and hotkey, settings screen, Silero VAD for noisy rooms, installer, CI on GitHub Actions, high-resolution demo video | planned |
