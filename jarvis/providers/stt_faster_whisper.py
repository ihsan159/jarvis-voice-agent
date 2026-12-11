"""Faster-Whisper speech-to-text (runs locally, CPU or CUDA)."""

from __future__ import annotations

import numpy as np

from jarvis.providers.base import STTProvider


class FasterWhisperSTT(STTProvider):
    def __init__(self, model: str = "base.en", device: str = "auto", compute_type: str = "int8"):
        from faster_whisper import WhisperModel  # heavy import, loaded lazily

        self.model = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        if sample_rate != 16000:
            audio = resample(audio, sample_rate, 16000)
        audio = audio.astype(np.float32).flatten()
        if audio.size == 0:
            return ""
        segments, _info = self.model.transcribe(audio, beam_size=5, vad_filter=True)
        return " ".join(s.text.strip() for s in segments).strip()


def resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Simple linear resampler (good enough for speech)."""
    audio = np.asarray(audio, dtype=np.float32).flatten()
    if src_rate == dst_rate or audio.size == 0:
        return audio
    n_out = int(round(audio.size * dst_rate / src_rate))
    x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)
