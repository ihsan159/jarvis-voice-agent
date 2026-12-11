"""Factories that pick a provider implementation by name (from Settings).
Register new engines here to make them selectable via .env."""

from __future__ import annotations

from typing import Callable

from jarvis.config import Settings
from jarvis.providers.base import LLMProvider, STTProvider, TTSProvider


def _claude(s: Settings) -> LLMProvider:
    from jarvis.providers.llm_claude import ClaudeProvider

    return ClaudeProvider(
        model=s.llm_model,
        effort=s.llm_effort,
        max_tokens=s.llm_max_tokens,
        fallbacks=s.llm_fallbacks,
        web_search=s.web_search,
    )


def _gemini(s: Settings) -> LLMProvider:
    from jarvis.providers.llm_gemini import GeminiProvider

    return GeminiProvider(
        model=s.gemini_model,
        max_tokens=s.llm_max_tokens,
        fallback_models=s.gemini_fallback_models,
    )


def _faster_whisper(s: Settings) -> STTProvider:
    from jarvis.providers.stt_faster_whisper import FasterWhisperSTT

    return FasterWhisperSTT(s.whisper_model, s.whisper_device, s.whisper_compute_type)


def _piper(s: Settings) -> TTSProvider:
    from jarvis.providers.tts_piper import PiperTTS

    return PiperTTS(s.piper_voice)


LLM_PROVIDERS: dict[str, Callable[[Settings], LLMProvider]] = {"claude": _claude, "gemini": _gemini}
STT_PROVIDERS: dict[str, Callable[[Settings], STTProvider]] = {"faster_whisper": _faster_whisper}
TTS_PROVIDERS: dict[str, Callable[[Settings], TTSProvider]] = {"piper": _piper}


def _pick(table: dict, name: str, kind: str):
    try:
        return table[name]
    except KeyError:
        raise ValueError(f"Unknown {kind} provider '{name}'. Options: {sorted(table)}") from None


def create_llm(s: Settings) -> LLMProvider:
    return _pick(LLM_PROVIDERS, s.llm_provider, "LLM")(s)


def create_stt(s: Settings) -> STTProvider:
    return _pick(STT_PROVIDERS, s.stt_provider, "STT")(s)


def create_tts(s: Settings) -> TTSProvider:
    return _pick(TTS_PROVIDERS, s.tts_provider, "TTS")(s)
