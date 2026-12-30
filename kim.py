import os
import time

from config import INITIAL_HISTORY, OLLAMA_MODEL
from llm import stream_reply
from stt import Listener, record_until_enter
from tts import Speaker
from wakeListen import (
    calibrate_threshold,
    capture_utterance,
    extract_wake_command,
    play_chime,
)

WAKE_MODE = os.getenv("KIM_MODE", "wake").strip().lower() != "enter"


def _listen_for_wake_command(listener: Listener, threshold: float) -> str | None:
    """Blocks until 'Hey Kim' is heard :return the command text after it"""
    audio = capture_utterance(
        speech_threshold=threshold,
        silence_duration_s=0.85,
        min_speech_s=0.25,
        max_record_s=10.0,
        start_timeout_s=None,
        on_speech_start=lambda: print(
            "[STATE]LISTENING |Hearing voices...", flush=True
        ),
    )
    if audio is None:
        return None
    print("[STATE] TRANSCRIBING |Checking for 'Hey Kim'", flush=True)
    text = listener.transcribe(audio)
    if not text:
        return None
    triggered, command = extract_wake_command(text)
    if not triggered:
        print(f"[IGNORED] {text}", flush=True)
        return None
    if command:
        return command
    # Two- step alexa flow : user saud only hey kim and paused
    play_chime()
    print("[STATE] LISTENING |Say your command...", flush=True)
    cmd_audio = capture_utterance(
        speech_threshold=threshold,
        silence_duration_s=1.0,
        min_speech_s=0.25,
        max_record_s=10.0,
        start_timeout_s=5.0,
    )
    if cmd_audio is None:
        print("[WAKE] Timed out waiting for command ", flush=True)
        return None
    print("[STATE] TRANSCRIBING | Decoding command", flush=True)
    cmd_text = listener.transcribe(cmd_audio)
    return cmd_text or None


def main() -> None:
    print("[STATE] BOOTING | Loading Whisper STT & Piper TTS", flush=True)  # [NEW]
    print("Loading local STT and TTS models...", flush=True)
    listener = Listener()
    speaker = Speaker()
    history = list(INITIAL_HISTORY)

    threshold = calibrate_threshold() if WAKE_MODE else 0.015

    mode_label = "wake ('Hey Kim')" if WAKE_MODE else "manual (Enter)"
    print(f"Kim ready ({mode_label}). Connected to {OLLAMA_MODEL}", flush=True)
    next_status = (
        "Background listening — say 'Hey Kim'"
        if WAKE_MODE
        else "Click TALK / DONE to speak"
    )
    try:
        while True:
            print(
                f"[STATE] READY | {next_status}", flush=True
            )  # [NEW] resets ring after speaking
            next_status = (
                "Background listening — say 'Hey Kim'"
                if WAKE_MODE
                else "Click TALK / DONE to speak"
            )
            if WAKE_MODE:
                text = _listen_for_wake_command(listener, threshold)
                if not text:
                    continue
            else:
                audio = record_until_enter()
                print("[STATE] TRANSCRIBING |Whisper decoding speech", flush=True)
                text = listener.transcribe(audio)
                if not text:
                    print("Didn't catch anything. Try again.", flush=True)
                    next_status = "Didn't catch anything — click TALK / DONE"
                    continue
            print(f"Heard: {text}", flush=True)
            if text.lower().strip(" .!?") in {"exit", "quit", "goodbye"}:
                print("[STATE] SPEAKING | Saying goodbye", flush=True)
                speaker.speak("Goodbye.")
                break

            stream_reply(history, text, on_sentence=speaker.enqueue)
            speaker.wait()
    except (KeyboardInterrupt, EOFError):
        print("\nExiting Kim.", flush=True)
    finally:
        speaker.close()


if __name__ == "__main__":
    main()
