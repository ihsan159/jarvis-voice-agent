"""JARVIS command-line app.

    python -m jarvis            # voice mode: push-to-talk -> Whisper -> Claude -> Piper
    python -m jarvis --text     # type instead of talk (still speaks unless --mute)
"""

from __future__ import annotations

import argparse
import logging
import sys

from jarvis.app import build_agent
from jarvis.config import Settings

BANNER = "JARVIS online. {hint} Say or type 'exit' to quit."


def console_confirm(speak=None):
    def confirm(summary: str) -> bool:
        question = f"Shall I {summary}?"
        print(f"\n[confirm] {question} [y/N] ", end="", flush=True)
        if speak:
            speak(question)
        return input().strip().lower() in {"y", "yes"}

    return confirm


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jarvis", description="JARVIS voice assistant")
    parser.add_argument("--text", action="store_true", help="type instead of using the microphone")
    parser.add_argument("--mute", action="store_true", help="don't speak replies")
    parser.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    parser.add_argument("--env", default=".env", help="path to .env file")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    if args.list_devices:
        from jarvis.audio.io import list_devices

        print(list_devices())
        return 0

    settings = Settings.from_env(args.env)

    speak = None
    if not args.mute:
        from jarvis.audio.io import play
        from jarvis.providers.registry import create_tts

        print("Loading voice...", flush=True)
        tts = create_tts(settings)

        def speak(text: str) -> None:
            if text:
                play(tts.synthesize(text))

    stt = None
    if not args.text:
        from jarvis.providers.registry import create_stt

        print(f"Loading speech recognition ({settings.whisper_model})...", flush=True)
        stt = create_stt(settings)

    agent = build_agent(settings, confirm=console_confirm(speak))
    hint = "Type your message." if args.text else "Press Enter to talk, Enter again to stop."
    print(BANNER.format(hint=hint))
    if speak:
        speak("Good day. JARVIS at your service.")

    while True:
        try:
            if stt is None:
                user_text = input("\nyou> ")
            else:
                from jarvis.audio.io import record_push_to_talk

                input("\n[Enter] to talk...")
                print("Listening... [Enter] to stop", flush=True)
                audio = record_push_to_talk(settings.sample_rate)
                user_text = stt.transcribe(audio, settings.sample_rate)
                print(f"you> {user_text}")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text.strip():
            continue
        if user_text.strip().lower().rstrip(".!") in {"exit", "quit", "goodbye", "goodbye jarvis"}:
            if speak:
                speak("Goodbye.")
            break
        try:
            reply = agent.chat(user_text)
        except Exception as exc:  # keep the session alive on API/network errors
            print(f"[error] {exc}", file=sys.stderr)
            continue
        for ev in reply.tool_events:
            print(f"  [tool] {ev.name} {'(error)' if ev.is_error else ''}")
        print(f"jarvis> {reply.text}")
        if speak:
            speak(reply.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
