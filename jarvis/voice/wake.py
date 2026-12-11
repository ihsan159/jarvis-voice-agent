"""Wake-word detection.

Two engines:
- ``openwakeword``: a small neural model listening for "hey jarvis" on every
  audio frame. Accurate and cheap, needs `pip install openwakeword`.
- ``keyword``: no extra install. Each utterance is transcribed by Whisper and
  JARVIS reacts when the text contains the wake word ("Jarvis, what time is it?").
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

import numpy as np


class FrameWakeDetector(ABC):
    """Detects the wake word from raw audio frames (16 kHz float32)."""

    @abstractmethod
    def process(self, frame: np.ndarray) -> bool: ...

    def reset(self) -> None:  # pragma: no cover - optional
        pass


class OpenWakeWordDetector(FrameWakeDetector):
    CHUNK = 1280  # openWakeWord expects 80 ms of 16 kHz int16 audio

    def __init__(self, model: str = "hey_jarvis", threshold: float = 0.5):
        import openwakeword
        from openwakeword.model import Model

        try:
            openwakeword.utils.download_models(model_names=[model])
        except Exception:  # already downloaded / offline: Model() will say if it's missing
            pass
        self.model = Model(wakeword_models=[model], inference_framework="onnx")
        self.threshold = threshold
        self._buf = np.zeros(0, dtype=np.int16)

    def process(self, frame: np.ndarray) -> bool:
        pcm = (np.clip(np.asarray(frame, dtype=np.float32), -1, 1) * 32767).astype(np.int16)
        self._buf = np.concatenate([self._buf, pcm])
        hit = False
        while self._buf.size >= self.CHUNK:
            chunk, self._buf = self._buf[: self.CHUNK], self._buf[self.CHUNK :]
            scores = self.model.predict(chunk)
            if scores and max(scores.values()) >= self.threshold:
                hit = True
        if hit:
            self.reset()
        return hit

    def reset(self) -> None:
        self._buf = np.zeros(0, dtype=np.int16)
        try:
            self.model.reset()
        except Exception:
            pass


def strip_wake_word(text: str, wake_word: str = "jarvis") -> str | None:
    """Return the command after the wake word, "" if only the wake word was said,
    or None if the wake word wasn't said. Tolerates "hey", "ok", punctuation and
    common Whisper spellings."""
    variants = {wake_word.lower(), "jarvis", "jervis", "travis", "javis"} if wake_word.lower() == "jarvis" else {wake_word.lower()}
    pattern = r"\b(?:hey|hi|ok|okay|yo)?[\s,]*(?:" + "|".join(map(re.escape, sorted(variants))) + r")\b[\s,.!?:;-]*"
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        return None
    rest = (text[: m.start()] + " " + text[m.end():]).strip(" ,.!?")
    return rest


def create_wake_detector(engine: str, model: str = "hey_jarvis", threshold: float = 0.5,
                         log=print) -> FrameWakeDetector | None:
    """Return a frame detector, or None to use the keyword (Whisper) fallback."""
    if engine == "keyword":
        return None
    try:
        return OpenWakeWordDetector(model=model, threshold=threshold)
    except ImportError:
        if engine == "openwakeword":
            raise
        log("(openwakeword not installed: using the 'Jarvis, ...' keyword wake word instead)")
        return None
