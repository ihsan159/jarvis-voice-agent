"""JARVIS command-line app.

    python -m jarvis                 # hands-free: say "Hey Jarvis", then your question
    python -m jarvis --mode vad      # always listening, no wake word
    python -m jarvis --mode ptt      # push-to-talk with the Enter key
    python -m jarvis --text          # type instead of talk (still speaks unless --mute)
"""

from __future__ import annotations

import argparse
import logging
import sys

from jarvis.app import build_agent
from jarvis.config import Settings

EXIT_WORDS = {"exit", "quit", "goodbye", "goodbye jarvis"}


def console_confirm(speaker=None):
    def confirm(summary: str) -> bool:
        question = f"Shall I {summary}?"
        if speaker is not None:
            speaker.say(question)
        print(f"\n[confirm] {question} [y/N] ", end="", flush=True)
        return input().strip().lower() in {"y", "yes"}

    return confirm


def make_speaker(settings: Settings):
    from jarvis.audio.io import play
    from jarvis.providers.registry import create_tts
    from jarvis.voice.speaker import SentenceSpeaker

    import sounddevice as sd

    print("Loading voice...", flush=True)
    return SentenceSpeaker(create_tts(settings), play=play, stop_playback=sd.stop)


def text_loop(agent, speaker, stream: bool) -> None:
    print("JARVIS online. Type your message. Type 'exit' to quit.")
    while True:
        try:
            user_text = input("\nyou> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not user_text.strip():
            continue
        if user_text.strip().lower().rstrip(".!") in EXIT_WORDS:
            if speaker:
                speaker.say("Goodbye.")
                speaker.wait()
            return
        try:
            if speaker and stream:
                speaker.begin_reply()
                reply = agent.chat(user_text, on_text=speaker.feed)
                speaker.flush()
            else:
                reply = agent.chat(user_text)
                if speaker:
                    speaker.say(reply.text)
        except Exception as exc:
            print(f"[error] {exc}", file=sys.stderr)
            continue
        for ev in reply.tool_events:
            print(f"  [tool] {ev.name}{' (error)' if ev.is_error else ''}")
        print(f"jarvis> {reply.text}")
        if speaker:
            speaker.wait()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jarvis", description="JARVIS voice assistant")
    parser.add_argument("--text", action="store_true", help="type instead of using the microphone")
    parser.add_argument("--mute", action="store_true", help="don't speak replies")
    parser.add_argument("--mode", choices=["wake", "vad", "ptt"], help="how JARVIS listens (default from .env)")
    parser.add_argument("--barge-in", action="store_true", help="let your voice interrupt JARVIS")
    parser.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    parser.add_argument("--env", default=".env", help="path to .env file")
    parser.add_argument("--background", action="store_true",
                        help="run hidden (no window): output goes to data/jarvis.log, one copy at a time")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    if args.background:
        from jarvis.background import enter_background

        if not enter_background():
            return 0  # another JARVIS is already running
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    if args.list_devices:
        from jarvis.audio.io import list_devices

        print(list_devices())
        return 0

    settings = Settings.from_env(args.env)
    speaker = None if args.mute else make_speaker(settings)
    agent = build_agent(settings, confirm=console_confirm(speaker))

    if args.text and not args.background:
        text_loop(agent, speaker, settings.stream_speech)
        return 0
    if speaker is None:
        print("Voice mode needs speech output; drop --mute or use --text.", file=sys.stderr)
        return 2

    from jarvis.providers.registry import create_stt
    from jarvis.voice.session import VoiceOptions, VoiceSession

    mode = args.mode or settings.listen_mode
    if args.background and mode == "ptt":
        mode = "wake"  # no keyboard in the background
    print(f"Loading speech recognition ({settings.whisper_model})...", flush=True)
    stt = create_stt(settings)
    options = VoiceOptions(
        mode=mode,
        wake_word=settings.wake_word,
        sample_rate=settings.sample_rate,
        vad_factor=settings.vad_factor,
        vad_min_rms=settings.vad_min_rms,
        silence_ms=settings.silence_ms,
        followup_s=settings.followup_s,
        barge_in=args.barge_in or settings.barge_in,
        barge_in_min_rms=settings.barge_in_min_rms,
        stream_speech=settings.stream_speech,
        always_on=args.background,
    )

    if mode == "ptt":
        from jarvis.audio.io import record_push_to_talk

        def record():
            input("\n[Enter] to talk...")
            print("Listening... [Enter] to stop", flush=True)
            return record_push_to_talk(settings.sample_rate)

        session = VoiceSession(agent, stt, speaker, mic=None, options=options, record_ptt=record)
        agent.confirm = session.voice_confirm  # answer "yes" / "no" out loud
        _run(session)
        return 0

    from jarvis.audio.mic import MicStream

    wake = None
    if mode == "wake":
        from jarvis.voice.wake import create_wake_detector

        wake = create_wake_detector(settings.wake_engine, settings.oww_model, settings.wake_threshold)
    with MicStream(settings.sample_rate, options.frame_ms) as mic:
        session = VoiceSession(agent, stt, speaker, mic=mic, options=options, wake_detector=wake)
        agent.confirm = session.voice_confirm  # answer "yes" / "no" out loud
        _run(session)
    return 0


def _run(session) -> None:
    try:
        session.run()
    except KeyboardInterrupt:
        print("\nGoodbye.")


if __name__ == "__main__":
    raise SystemExit(main())
