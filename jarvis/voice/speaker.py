"""Speak a reply sentence by sentence while it is still being generated.

Text deltas go in with ``feed()``; complete sentences are synthesised and played
by a background thread, so JARVIS starts talking after the first sentence
instead of after the whole reply. ``stop()`` interrupts playback (barge-in).
"""

from __future__ import annotations

import queue
import re
import threading
from typing import Callable

from jarvis.providers.base import SpeechAudio, TTSProvider

_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(])|(?<=[.!?:;])\n+|\n{2,}")


def split_sentences(buffer: str) -> tuple[list[str], str]:
    """Split off complete sentences; return (sentences, remaining partial text)."""
    sentences: list[str] = []
    start = 0
    for m in _SENTENCE_END.finditer(buffer):
        piece = buffer[start : m.start()].strip()
        if piece:
            sentences.append(piece)
        start = m.end()
    return sentences, buffer[start:]


def clean_for_speech(text: str) -> str:
    """Drop markdown symbols that sound bad when read aloud."""
    text = re.sub(r"https?://\S+", "the link", text)
    text = re.sub(r"[*_`#>|]+", "", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.MULTILINE)
    return re.sub(r"\s+", " ", text).strip()


class SentenceSpeaker:
    def __init__(
        self,
        tts: TTSProvider,
        play: Callable[[SpeechAudio], None],
        stop_playback: Callable[[], None] = lambda: None,
        min_chars: int = 20,
    ):
        self.tts = tts
        self.play = play
        self.stop_playback = stop_playback
        self.min_chars = min_chars  # merge very short sentences ("Right.") with the next
        self._buffer = ""
        self._pending = ""
        self._q: "queue.Queue[str | None]" = queue.Queue()
        self._idle = threading.Event()
        self._idle.set()
        self._lock = threading.Lock()
        self._outstanding = 0  # sentences queued or playing
        self._interrupted = threading.Event()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    # ------------------------------------------------------------ input
    def feed(self, delta: str) -> None:
        if self._interrupted.is_set():
            return
        self._buffer += delta
        sentences, self._buffer = split_sentences(self._buffer)
        for s in sentences:
            self._queue_text(s)

    def flush(self) -> None:
        """Speak whatever is left (end of reply)."""
        rest, self._buffer = self._buffer.strip(), ""
        if rest:
            self._queue_text(rest)
        if self._pending:
            self._enqueue(self._pending)
            self._pending = ""

    def say(self, text: str) -> None:
        self._interrupted.clear()
        self.feed(text + " ")
        self.flush()

    def _queue_text(self, sentence: str) -> None:
        self._pending = f"{self._pending} {sentence}".strip()
        if len(self._pending) >= self.min_chars:
            self._enqueue(self._pending)
            self._pending = ""

    def _enqueue(self, text: str) -> None:
        text = clean_for_speech(text)
        if text and not self._interrupted.is_set():
            with self._lock:
                self._outstanding += 1
                self._idle.clear()
            self._q.put(text)

    # ------------------------------------------------------------ control
    def begin_reply(self) -> None:
        self._interrupted.clear()
        self._buffer = self._pending = ""

    def stop(self) -> None:
        """Barge-in: drop queued sentences and cut the current one."""
        self._interrupted.set()
        self._buffer = self._pending = ""
        while not self._q.empty():
            try:
                if self._q.get_nowait() is not None:
                    self._done_one()
            except queue.Empty:
                break
        self.stop_playback()

    def _done_one(self) -> None:
        with self._lock:
            self._outstanding = max(0, self._outstanding - 1)
            if self._outstanding == 0:
                self._idle.set()

    @property
    def interrupted(self) -> bool:
        return self._interrupted.is_set()

    @property
    def busy(self) -> bool:
        return not self._idle.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._idle.wait(timeout)

    def close(self) -> None:
        self._q.put(None)

    # ------------------------------------------------------------ worker
    def _run(self) -> None:
        while True:
            text = self._q.get()
            if text is None:
                return
            try:
                if not self._interrupted.is_set():
                    audio = self.tts.synthesize(text)
                    if not self._interrupted.is_set():
                        self.play(audio)
            except Exception:  # a TTS hiccup must not kill the speaker thread
                pass
            finally:
                self._done_one()
