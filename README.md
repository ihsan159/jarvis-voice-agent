# JARVIS – personal AI voice agent

A modular voice assistant: **Faster-Whisper** hears you, **Claude** thinks and uses
tools, **Piper** speaks back. It remembers you (SQLite), reads PDFs (PyMuPDF),
searches the web, and can open apps or web pages **only after you confirm**.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design and roadmap.

## Quick start (Windows 11, PowerShell)

Requires Python 3.10–3.13 (64-bit).

```powershell
cd jarvis
py -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt

copy .env.example .env               # then put your key in ANTHROPIC_API_KEY
python -m piper_tts.download_voices en_GB-alan-medium --download-dir voices

python -m jarvis --text --mute       # 1. check the brain works (typing only)
python -m jarvis --text              # 2. add the voice
python -m jarvis                     # 3. hands-free: say "Hey Jarvis, what time is it?"
```

**No Anthropic credit yet? Use Gemini for free.** Get a key at
https://aistudio.google.com/apikey, then in `.env` set `GEMINI_API_KEY=your-key`
and `JARVIS_LLM_PROVIDER=gemini`. Everything works the same except Claude's web
search, which is only available with Claude.

Claude credentials: put an API key from https://console.anthropic.com in `.env`
as `ANTHROPIC_API_KEY`, or sign in with `ant auth login` and leave it blank.

The first voice run downloads the Whisper model (`base.en`, ~150 MB) to your
Hugging Face cache. With an NVIDIA GPU set `JARVIS_WHISPER_DEVICE=cuda` and
`JARVIS_WHISPER_COMPUTE_TYPE=float16`.

Or just double-click `start_jarvis.bat` (voice) or `start_jarvis_text.bat` (typing).

### Always on, like Siri

Double-click **`install_autostart.bat`** once. JARVIS then runs hidden in the
background (no window) and starts by itself every time you sign in to Windows.
Just say "Hey Jarvis".

| File | What it does |
|---|---|
| `jarvis_background.vbs` | start JARVIS hidden right now |
| `stop_jarvis.bat` | stop the background JARVIS |
| `install_autostart.bat` / `uninstall_autostart.bat` | turn start-at-sign-in on / off |

In the background "Goodbye" just ends the conversation; say "Hey Jarvis, shut down"
to stop it. Its output goes to `data/jarvis.log`.

### Talking to JARVIS

| Mode | Start with | How it works |
|---|---|---|
| Wake word (default) | `python -m jarvis` | Say "Hey Jarvis" (or "Jarvis, what time is it?"). After it answers you have a few seconds for a follow-up without the wake word. |
| Always listening | `python -m jarvis --mode vad` | Every sentence you say is a command. |
| Push-to-talk | `python -m jarvis --mode ptt` | Enter to talk, Enter to stop. |
| Interrupt | add `--barge-in` | Talk over JARVIS to stop it. Best with headphones. |

JARVIS starts speaking the first sentence while the rest of the reply is still
being written. Say "goodbye" to quit.

### Microphone trouble

- `python -m jarvis --list-devices` shows input/output devices.
- Windows Settings → Privacy & security → Microphone → allow desktop apps.
- It reacts to background noise: raise `JARVIS_VAD_MIN_RMS` (e.g. 0.02) in `.env`.
- It cuts you off mid-sentence: raise `JARVIS_SILENCE_MS` (e.g. 1200).

## Web UI

```powershell
uvicorn jarvis.api.server:app --reload       # terminal 1, http://127.0.0.1:8000/docs
streamlit run ui/streamlit_app.py            # terminal 2
```

Computer-control tools are denied over the API until the confirmation flow
lands (phase 3); use the CLI for those.

## Things to say

- "Remember that I prefer answers in metric units."
- "What's the latest news about the James Webb telescope?"
- "Summarise chapter two of thesis.pdf." (put PDFs in `data/docs/`)
- "Open notepad." → JARVIS asks "Shall I launch notepad?" and you answer yes or no out loud.

## Configuration

All settings live in `.env` (see `.env.example`). Highlights:

| Variable | Default | Meaning |
|---|---|---|
| `JARVIS_LLM_PROVIDER` | `claude` | `claude` or `gemini` |
| `JARVIS_GEMINI_MODEL` | `gemini-flash-latest` | used when provider is `gemini` |
| `JARVIS_LLM_MODEL` | `claude-opus-5-5` | `claude-sonnet-5-5` is faster and cheaper |
| `JARVIS_LLM_EFFORT` | `low` | thinking depth: low → max |
| `JARVIS_LLM_FALLBACKS` | `true` | server-side refusal fallbacks (beta) |
| `JARVIS_WEB_SEARCH` | `true` | Claude's built-in web search tool |
| `JARVIS_WHISPER_MODEL` | `base.en` | bigger = more accurate, slower |
| `JARVIS_PIPER_VOICE` | `voices/en_GB-alan-medium.onnx` | any Piper voice |
| `JARVIS_APP_ALLOWLIST` | notepad, calculator, explorer, vscode | apps JARVIS may launch |

## Swapping providers

Implement `STTProvider`, `TTSProvider` or `LLMProvider` from
`jarvis/providers/base.py`, add a factory to the tables in
`jarvis/providers/registry.py`, and set `JARVIS_*_PROVIDER` in `.env`.

## Tests

```powershell
pytest
```

The suite uses a scripted fake LLM and fake audio engines, so it needs no API
key, microphone or model downloads.
