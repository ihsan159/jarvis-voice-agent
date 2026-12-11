"""Hands-free voice conversation loop.

Modes:
- ``wake``: wait for "Hey Jarvis" (or "Jarvis, ..."), answer, then keep listening
  for a few seconds for a follow-up without needing the wake word again.
- ``vad``: always listening; every utterance is a command.
- ``ptt``: push-to-talk with the Enter key (phase 1 behaviour).
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from jarvis.agent.loop import Agent
from jarvis.audio.vad import EnergyVAD, UtteranceSegmenter
from jarvis.providers.base import STTProvider
from jarvis.voice.speaker import SentenceSpeaker
from jarvis.voice.wake import FrameWakeDetector, strip_wake_word

_NO = re.compile(r"\b(no|nope|nah|don'?t|do not|cancel|stop|negative|never|not now|wait)\b", re.I)
_YES = re.compile(
    r"\b(yes|yeah|yep|yup|sure|ok|okay|go ahead|do it|please do|confirm(ed)?|affirmative|of course|correct|absolutely)\b",
    re.I,
)


def parse_yes_no(text: str) -> bool | None:
    """True for a clear yes, False for a clear no, None if unclear. "No" wins ties,
    so anything hesitant is never taken as permission."""
    if _NO.search(text or ""):
        return False
    if _YES.search(text or ""):
        return True
    return None


EXIT_PHRASES = {"exit", "quit", "goodbye", "goodbye jarvis", "stop listening", "go to sleep"}
# In always-on (background) mode "goodbye" just ends the conversation; these quit.
SHUTDOWN_PHRASES = {"shut down", "shutdown", "shut down jarvis", "turn off", "turn yourself off", "quit jarvis"}


@dataclass
class VoiceOptions:
    mode: str = "wake"  # wake | vad | ptt
    wake_word: str = "jarvis"
    sample_rate: int = 16000
    frame_ms: int = 30
    vad_factor: float = 3.0
    vad_min_rms: float = 0.01
    silence_ms: int = 800
    max_utterance_s: int = 15
    followup_s: float = 6.0
    command_timeout_s: float = 6.0
    continuation_ms: int = 600  # speech this soon after the wake word is the command
    barge_in: bool = False
    barge_in_min_rms: float = 0.06
    barge_in_ms: int = 300
    stream_speech: bool = True
    always_on: bool = False  # background mode: keep listening after "goodbye"


class VoiceSession:
    def __init__(
        self,
        agent: Agent,
        stt: STTProvider,
        speaker: SentenceSpeaker,
        mic=None,  # MicStream-like: read(timeout) / clear(); not needed for ptt
        options: VoiceOptions | None = None,
        wake_detector: FrameWakeDetector | None = None,
        record_ptt: Callable[[], np.ndarray] | None = None,
        output: Callable[[str], None] = print,
    ):
        self.agent = agent
        self.stt = stt
        self.speaker = speaker
        self.mic = mic
        self.opt = options or VoiceOptions()
        self.wake_detector = wake_detector
        self.record_ptt = record_ptt
        self.out = output
        self.segmenter = UtteranceSegmenter(
            EnergyVAD(factor=self.opt.vad_factor, min_rms=self.opt.vad_min_rms),
            frame_ms=self.opt.frame_ms,
            silence_ms=self.opt.silence_ms,
            max_ms=self.opt.max_utterance_s * 1000,
        )
        self.in_followup = False
        self.running = True
        self._confirming = threading.Event()

    # ------------------------------------------------------------ main loop
    def run(self, greeting: str | None = "Good day. JARVIS at your service.") -> None:
        if greeting:
            self.speaker.say(greeting)
            self._wait_speaking()
        self.out(self._hint())
        while self.running:
            text = self.next_command()
            if not text:
                continue
            self.out(f"you> {text}")
            phrase = text.strip().lower().rstrip(".!")
            if phrase in SHUTDOWN_PHRASES or (phrase in EXIT_PHRASES and not self.opt.always_on):
                self.speaker.say("Shutting down. Goodbye." if self.opt.always_on else "Goodbye.")
                self._wait_speaking()
                break
            if phrase in EXIT_PHRASES:  # always-on: end the conversation, keep listening
                self.in_followup = False
                self.speaker.say("Goodbye. Just say Hey Jarvis when you need me.")
                self._wait_speaking()
                continue
            self.respond(text)

    def _hint(self) -> str:
        return {
            "wake": f"Listening for the wake word. Say 'Hey {self.opt.wake_word.title()}'.",
            "vad": "Listening. Just start talking.",
            "ptt": "Press Enter to talk, Enter again to stop.",
        }.get(self.opt.mode, "")

    # ------------------------------------------------------------ listening
    def transcribe(self, audio: np.ndarray | None) -> str:
        if audio is None or audio.size == 0:
            return ""
        return self.stt.transcribe(audio, self.opt.sample_rate).strip()

    def listen_utterance(self, timeout_s: float | None = None) -> np.ndarray | None:
        """Block until one utterance is captured, or None if nobody spoke in time."""
        self.segmenter.reset()
        start = time.monotonic()
        while self.running:
            frame = self.mic.read(timeout=0.5)
            if frame is not None:
                audio = self.segmenter.feed(frame)
                if audio is not None:
                    return audio
            if timeout_s is not None and not self.segmenter.active and time.monotonic() - start > timeout_s:
                return None
        return None

    def wait_for_wake(self) -> bool:
        self.wake_detector.reset()
        while self.running:
            frame = self.mic.read(timeout=0.5)
            if frame is not None and self.wake_detector.process(frame):
                return True
        return False

    def _ack_and_listen(self) -> str:
        self.speaker.say("Yes?")
        self._wait_speaking()
        return self.transcribe(self.listen_utterance(self.opt.command_timeout_s))

    def _command_after_wake(self) -> str:
        """Handle "Hey Jarvis, what time is it?" said in one breath: if speech carries
        on right after the wake word, that is the command. Otherwise say "Yes?"."""
        self.segmenter.reset()
        window = max(1, self.opt.continuation_ms // self.opt.frame_ms)
        seen = 0
        while self.running and (seen < window or self.segmenter.active):
            frame = self.mic.read(timeout=0.5)
            if frame is None:
                seen += 1
                continue
            seen += 1
            audio = self.segmenter.feed(frame)
            if audio is not None:
                text = self.transcribe(audio)
                command = strip_wake_word(text, self.opt.wake_word)
                command = text if command is None else command
                if command:
                    return command
                break
        return self._ack_and_listen()

    def next_command(self) -> str:
        mode = self.opt.mode
        if mode == "ptt":
            return self.transcribe(self.record_ptt())
        if mode == "vad":
            return self.transcribe(self.listen_utterance())

        # wake mode
        if self.in_followup:
            self.in_followup = False
            text = self.transcribe(self.listen_utterance(self.opt.followup_s))
            if text:
                return text
            self.out("(waiting for wake word)")
        if self.wake_detector is not None:
            if not self.wait_for_wake():
                return ""
            self.out("[wake word]")
            return self._command_after_wake()
        # keyword fallback: transcribe each utterance and look for the wake word
        heard = self.transcribe(self.listen_utterance())
        command = strip_wake_word(heard, self.opt.wake_word) if heard else None
        if command is None:
            return ""
        self.out("[wake word]")
        return command if command else self._ack_and_listen()

    # ------------------------------------------------------------ speaking
    def respond(self, text: str) -> None:
        self.speaker.begin_reply()
        stop_monitor = threading.Event()
        monitor = None
        if self.opt.barge_in and self.mic is not None:
            monitor = threading.Thread(target=self._barge_in_monitor, args=(stop_monitor,), daemon=True)
            monitor.start()
        try:
            if self.opt.stream_speech:
                reply = self.agent.chat(text, on_text=self.speaker.feed)
                self.speaker.flush()
            else:
                reply = self.agent.chat(text)
                self.speaker.feed(reply.text + " ")
                self.speaker.flush()
            for ev in reply.tool_events:
                self.out(f"  [tool] {ev.name}{' (error)' if ev.is_error else ''}")
            self.out(f"jarvis> {reply.text}")
        except Exception as exc:  # keep the conversation alive on API/network errors
            self.out(f"[error] {exc}")
            self.speaker.say("Sorry, I ran into a problem reaching my brain. Please try again.")
        self._wait_speaking()
        stop_monitor.set()
        if monitor is not None:
            monitor.join(timeout=1)
        if self.speaker.interrupted:
            self.out("[interrupted]")
        if self.opt.mode == "wake":
            self.in_followup = True

    def voice_confirm(self, summary: str) -> bool:
        """Ask out loud before a computer action and take a spoken yes / no.
        Unclear or no answer counts as no."""
        self._confirming.set()
        try:
            self.speaker.flush()
            self._wait_speaking()
            question = f"Shall I {summary}? Please say yes or no."
            for attempt in range(2):
                self.out(f"[confirm] {question}")
                self.speaker.begin_reply()
                self.speaker.say(question)
                self._wait_speaking()
                if self.opt.mode == "ptt":
                    answer = self.transcribe(self.record_ptt())
                else:
                    answer = self.transcribe(self.listen_utterance(self.opt.command_timeout_s + 2))
                self.out(f"you> {answer or '(no answer)'}")
                decision = parse_yes_no(answer)
                if decision is not None:
                    self.speaker.begin_reply()
                    self.speaker.say("Very well." if decision else "Understood, I won't.")
                    self._wait_speaking()
                    return decision
                question = "Sorry, was that a yes or a no?"
            self.speaker.say("I'll take that as a no.")
            self._wait_speaking()
            return False
        finally:
            self.speaker.begin_reply()
            self._confirming.clear()

    def _wait_speaking(self) -> None:
        self.speaker.wait()
        if self.mic is not None:
            self.mic.clear()  # don't treat JARVIS's own voice as the next command

    def _barge_in_monitor(self, stop: threading.Event) -> None:
        loud_ms = 0
        while not stop.is_set():
            if self._confirming.is_set():  # the confirmation question owns the mic
                time.sleep(0.05)
                loud_ms = 0
                continue
            frame = self.mic.read(timeout=0.2)
            if frame is None:
                continue
            if not self.speaker.busy:
                loud_ms = 0
                continue
            level = float(np.sqrt(np.mean(np.square(frame)))) if frame.size else 0.0
            loud_ms = loud_ms + self.opt.frame_ms if level >= self.opt.barge_in_min_rms else 0
            if loud_ms >= self.opt.barge_in_ms:
                self.speaker.stop()
                return
