"""Continuous microphone stream that hands out fixed-size frames."""

from __future__ import annotations

import queue

import numpy as np


class MicStream:
    def __init__(self, sample_rate: int = 16000, frame_ms: int = 30, device=None):
        self.sample_rate = sample_rate
        self.frame_samples = int(sample_rate * frame_ms / 1000)
        self.device = device
        self._q: "queue.Queue[np.ndarray]" = queue.Queue()
        self._stream = None

    def _callback(self, indata, _frames, _time, _status):
        self._q.put(indata[:, 0].copy())

    def start(self) -> "MicStream":
        import sounddevice as sd

        self._stream = sd.InputStream(
            samplerate=self.sample_rate, channels=1, dtype="float32",
            blocksize=self.frame_samples, device=self.device, callback=self._callback,
        )
        self._stream.start()
        return self

    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def clear(self) -> None:
        """Drop buffered audio (e.g. JARVIS's own voice picked up while speaking)."""
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()
