"""Settings loaded from environment variables / .env (python-dotenv)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


def _bool(value: str | None, default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int(value: str | None, default: int) -> int:
    try:
        return int(value) if value not in (None, "") else default
    except ValueError:
        return default


def parse_allowlist(raw: str) -> dict[str, str]:
    """Parse ``name=command;name2=command2`` into a dict (names lower-cased)."""
    apps: dict[str, str] = {}
    for item in raw.split(";"):
        if "=" not in item:
            continue
        name, cmd = item.split("=", 1)
        if name.strip() and cmd.strip():
            apps[name.strip().lower()] = cmd.strip()
    return apps


@dataclass
class Settings:
    # LLM
    llm_provider: str = "claude"
    llm_model: str = "claude-opus-5-5"
    llm_effort: str = "low"
    llm_max_tokens: int = 4096
    llm_fallbacks: bool = True
    web_search: bool = True
    gemini_model: str = "gemini-flash-latest"
    gemini_fallback_models: list[str] = field(
        default_factory=lambda: ["gemini-flash-lite-latest", "gemini-2.5-flash"]
    )
    # STT
    stt_provider: str = "faster_whisper"
    whisper_model: str = "base.en"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    sample_rate: int = 16000
    # TTS
    tts_provider: str = "piper"
    piper_voice: Path = Path("voices/en_GB-alan-medium.onnx")
    # Memory / data
    db_path: Path = Path("data/jarvis.db")
    history_turns: int = 10
    docs_dir: Path = Path("data/docs")
    # Computer control
    app_allowlist: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls, env_file: str | os.PathLike | None = ".env") -> "Settings":
        if env_file and Path(env_file).exists():
            load_dotenv(env_file, override=False)
        e = os.environ.get
        return cls(
            llm_provider=e("JARVIS_LLM_PROVIDER", "claude"),
            llm_model=e("JARVIS_LLM_MODEL", "claude-opus-5-5"),
            llm_effort=e("JARVIS_LLM_EFFORT", "low"),
            llm_max_tokens=_int(e("JARVIS_LLM_MAX_TOKENS"), 4096),
            llm_fallbacks=_bool(e("JARVIS_LLM_FALLBACKS"), True),
            web_search=_bool(e("JARVIS_WEB_SEARCH"), True),
            gemini_model=e("JARVIS_GEMINI_MODEL", "gemini-flash-latest"),
            gemini_fallback_models=[
                m.strip()
                for m in e(
                    "JARVIS_GEMINI_FALLBACK_MODELS", "gemini-flash-lite-latest,gemini-2.5-flash"
                ).split(",")
                if m.strip()
            ],
            stt_provider=e("JARVIS_STT_PROVIDER", "faster_whisper"),
            whisper_model=e("JARVIS_WHISPER_MODEL", "base.en"),
            whisper_device=e("JARVIS_WHISPER_DEVICE", "cpu"),
            whisper_compute_type=e("JARVIS_WHISPER_COMPUTE_TYPE", "int8"),
            sample_rate=_int(e("JARVIS_SAMPLE_RATE"), 16000),
            tts_provider=e("JARVIS_TTS_PROVIDER", "piper"),
            piper_voice=Path(e("JARVIS_PIPER_VOICE", "voices/en_GB-alan-medium.onnx")),
            db_path=Path(e("JARVIS_DB_PATH", "data/jarvis.db")),
            history_turns=_int(e("JARVIS_HISTORY_TURNS"), 10),
            docs_dir=Path(e("JARVIS_DOCS_DIR", "data/docs")),
            app_allowlist=parse_allowlist(
                e(
                    "JARVIS_APP_ALLOWLIST",
                    "notepad=notepad.exe;calculator=calc.exe;explorer=explorer.exe",
                )
            ),
        )
