"""Microphone capture (push-to-talk) and speaker playback via sounddevice.
sounddevice wraps PortAudio, which uses the default Windows input/output devices."""

from __future__ import annotations

import queue
import threading

import numpy as np

from jarvis.providers.base import SpeechAudio


def list_devices() -> str:
    import sounddevice as sd

    return str(sd.query_devices())


def record_push_to_talk(sample_rate: int = 16000, device: int | str | None = None,
                        wait_for_stop=input) -> np.ndarray:
    """Record from the mic until ``wait_for_stop()`` returns (default: Enter key)."""
    import sounddevice as sd

    frames: "queue.Queue[np.ndarray]" = queue.Queue()

    def callback(indata, _frames, _time, status):  # runs on the audio thread
        if status:
            pass  # over/underflows are harmless for speech
        frames.put(indata.copy())

    with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32",
                        device=device, callback=callback):
        wait_for_stop()
    chunks = []
    while not frames.empty():
        chunks.append(frames.get())
    return np.concatenate(chunks).flatten() if chunks else np.zeros(0, dtype=np.float32)


def play(audio: SpeechAudio, device: int | str | None = None, block: bool = True) -> None:
    import sounddevice as sd

    if audio.samples.size == 0:
        return
    sd.play(audio.samples, audio.sample_rate, device=device)
    if block:
        sd.wait()


def play_async(audio: SpeechAudio) -> threading.Thread:
    t = threading.Thread(target=play, args=(audio,), daemon=True)
    t.start()
    return t
