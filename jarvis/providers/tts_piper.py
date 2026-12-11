"""Piper text-to-speech (local, fast neural voices)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from jarvis.providers.base import SpeechAudio, TTSProvider


class PiperTTS(TTSProvider):
    def __init__(self, voice_path: str | Path):
        voice_path = Path(voice_path)
        if not voice_path.exists():
            raise FileNotFoundError(
                f"Piper voice not found at {voice_path}. Download one with:\n"
                f"  python -m piper_tts.download_voices en_GB-alan-medium --download-dir voices"
            )
        try:
            from piper_tts import PiperVoice
        except ImportError:  # piper-tts < 1.9 used the `piper` package name
            from piper import PiperVoice

        self.voice = PiperVoice.load(str(voice_path))

    def synthesize(self, text: str) -> SpeechAudio:
        chunks = list(self.voice.synthesize(text))
        if not chunks:
            return SpeechAudio(np.zeros(0, dtype=np.int16), 22050)
        samples = np.concatenate([c.audio_int16_array for c in chunks])
        return SpeechAudio(samples=samples, sample_rate=chunks[0].sample_rate)
