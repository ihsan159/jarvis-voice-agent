"""Energy-based voice activity detection (pure numpy, no extra installs).

The detector learns the room's noise floor, then marks frames as speech when
their loudness rises clearly above it. ``UtteranceSegmenter`` turns a stream
of frames into complete utterances (speech start ... enough trailing silence).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def rms(frame: np.ndarray) -> float:
    frame = np.asarray(frame, dtype=np.float32)
    if frame.size == 0:
        return 0.0
    if np.abs(frame).max() > 1.5:  # int16 range -> normalise
        frame = frame / 32768.0
    return float(np.sqrt(np.mean(np.square(frame))))


@dataclass
class EnergyVAD:
    factor: float = 3.0  # speech must be this many times louder than the noise floor
    min_rms: float = 0.01  # absolute minimum loudness counted as speech
    noise_floor: float = 0.003
    adapt: float = 0.05  # how fast the noise floor follows quiet frames
    rise: float = 0.002  # how slowly it climbs during sound (steady fan/AC noise)

    def is_speech(self, frame: np.ndarray) -> bool:
        level = rms(frame)
        threshold = max(self.min_rms, self.noise_floor * self.factor)
        speech = level >= threshold
        # Quiet frames teach the floor quickly; loud ones only very slowly, so a
        # sentence doesn't raise it but a constant background noise eventually does.
        rate = self.rise if speech else self.adapt
        self.noise_floor = max(self.noise_floor + rate * (level - self.noise_floor), 1e-4)
        return speech


@dataclass
class UtteranceSegmenter:
    """Feed fixed-size frames; returns the utterance audio when one completes."""

    vad: EnergyVAD
    frame_ms: int = 30
    start_ms: int = 150  # continuous speech needed to start recording
    silence_ms: int = 800  # trailing silence that ends the utterance
    max_ms: int = 15000  # hard cap on utterance length
    preroll_ms: int = 300  # audio kept from just before speech started
    _frames: list = field(default_factory=list)
    _preroll: list = field(default_factory=list)
    _speech_run: int = 0
    _silence_run: int = 0
    active: bool = False

    def reset(self) -> None:
        self._frames, self._preroll = [], []
        self._speech_run = self._silence_run = 0
        self.active = False

    def feed(self, frame: np.ndarray) -> np.ndarray | None:
        speech = self.vad.is_speech(frame)
        if not self.active:
            self._preroll.append(frame)
            max_pre = max(1, self.preroll_ms // self.frame_ms)
            self._preroll = self._preroll[-max_pre:]
            self._speech_run = self._speech_run + 1 if speech else 0
            if self._speech_run * self.frame_ms >= self.start_ms:
                self.active = True
                self._frames = list(self._preroll)
                self._silence_run = 0
            return None

        self._frames.append(frame)
        self._silence_run = 0 if speech else self._silence_run + 1
        done = (
            self._silence_run * self.frame_ms >= self.silence_ms
            or len(self._frames) * self.frame_ms >= self.max_ms
        )
        if done:
            audio = np.concatenate(self._frames).astype(np.float32).flatten()
            self.reset()
            return audio
        return None
