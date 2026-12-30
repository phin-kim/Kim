from config import INITIAL_HISTORY, OLLAMA_MODEL
from llm import stream_reply
from stt import Listener, record_until_enter
from tts import Speaker


def main() -> None:
    print("[STATE] BOOTING | Loading Whisper STT & Piper TTS", flush=True)  # [NEW]
    print("Loading local STT and TTS models...", flush=True)
    listener = Listener()
    speaker = Speaker()
    history = list(INITIAL_HISTORY)

    print(f"Kim ready. Connected to {OLLAMA_MODEL}", flush=True)
    next_status = (
        "Click TALK / DONE to speak"  # [NEW] carries retry message across continue
    )
    try:
        while True:
            print(
                f"[STATE] READY | {next_status}", flush=True
            )  # [NEW] resets ring after speaking
            next_status = "Click TALK / DONE to speak"

            audio = record_until_enter()
            print("[STATE] TRANSCRIBING | Whisper decoding speech", flush=True)  # [NEW]
            text = listener.transcribe(audio)
            if not text:
                print("Didn't catch anything. Try again.", flush=True)
                next_status = "Didn't catch anything — click TALK / DONE"  # [NEW]
                continue

            # [CHANGED] "You:" -> "Heard:" so kim_gui.py doesn't double-count turns with llm.py's [PROMPT]
            print(f"Heard: {text}", flush=True)
            if text.lower().strip(" .!?") in {"exit", "quit", "goodbye"}:
                print("[STATE] SPEAKING | Saying goodbye", flush=True)  # [NEW]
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
