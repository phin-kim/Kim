from collections import deque
from pathlib import Path
import queue
import winsound

import numpy as np
from numpy.typing import NDArray
import sherpa_onnx
import sounddevice as sd

MODEL_DIR = (
    Path(__file__).parent
    / "models"
    / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
)
CHIME_SAMPLE_RATE = 44100
SAMPLE_RATE = 16000  # 16,000 samples/sec — matches both sherpa-onnx and Whisper
CHUNK_SECONDS = 0.1  # Read mic audio in 100 ms chunks
BLOCK_SIZE = int(SAMPLE_RATE * CHUNK_SECONDS)  # 1,600 samples per chunk
TAIL_SILENCE_SECONDS = 0.35

# Tuning knobs (we'll adjust these after your first test if needed)
KEYWORDS_SCORE = 1.5  # Higher = easier to trigger "Hey Kim"
KEYWORDS_THRESHOLD = 0.25  # Lower = more sensitive, higher = fewer false alarms
MAX_ACTIVE_PATHS = 8  # [UPDATED] Was 4 — keeps more candidates alive while decoding
PREFER_INT8 = False


def _find_model_file(directory: Path, prefix: str) -> Path:
    """Prefer the smaller, faster .int8.onnx files on CPU."""
    int8_matches = sorted(directory.glob(f"{prefix}*.int8.onnx"))
    if int8_matches:
        return int8_matches[0]
    matches = sorted(directory.glob(f"{prefix}*.onnx"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No '{prefix}*.onnx' model file found in {directory}")


def build_keyword_spotter(
    model_dir: Path = MODEL_DIR,
    keywords_score: float = KEYWORDS_SCORE,
    keywords_threshold: float = KEYWORDS_THRESHOLD,
) -> sherpa_onnx.KeywordSpotter:
    tokens = model_dir / "tokens.txt"
    keywords_file = model_dir / "keywords.txt"
    if not tokens.is_file() or not keywords_file.is_file():
        raise FileNotFoundError(
            f"Missing tokens.txt or keywords.txt in {model_dir}. "
            "Run setupWakeWord.py first."
        )

    encoder = _find_model_file(model_dir, "encoder")
    decoder = _find_model_file(model_dir, "decoder")
    joiner = _find_model_file(model_dir, "joiner")

    return sherpa_onnx.KeywordSpotter(
        tokens=str(tokens),
        encoder=str(encoder),
        decoder=str(decoder),
        joiner=str(joiner),
        num_threads=2,  # Matches the i7-6600U's 2 physical cores
        max_active_paths=4,
        keywords_file=str(keywords_file),
        keywords_score=keywords_score,
        keywords_threshold=keywords_threshold,
        num_trailing_blanks=1,
        provider="cpu",
    )


def _rms(chunk: NDArray[np.float32]) -> float:
    """Root Mean Square = average loudness of a chunk (0.0 is dead silent)."""
    return float(np.sqrt(np.mean(np.square(chunk))))


def play_chime() -> None:
    """Short rising two-tone beep confirming Kim heard the wake word."""
    winsound.Beep(740, 90)
    winsound.Beep(988, 110)


def _make_audio_queue() -> tuple[queue.Queue[NDArray[np.float32]], object]:
    """Buffer between Windows' audio callback thread and our main loop."""
    audio_q: queue.Queue[NDArray[np.float32]] = queue.Queue()

    def _callback(
        indata: NDArray[np.float32],
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        del frames, time_info, status
        # .copy() snapshots the chunk before sounddevice reuses its buffer
        audio_q.put(indata[:, 0].copy())

    return audio_q, _callback


def wait_for_wake_word(
    spotter: sherpa_onnx.KeywordSpotter,
    show_status: bool = True,
) -> str:
    """Blocks until 'Hey Kim' is heard, closes the mic, and returns the tag."""
    stream = spotter.create_stream()
    audio_q, callback = _make_audio_queue()

    if show_status:
        print("Listening for 'Hey Kim'... (Ctrl+C to stop)")

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=BLOCK_SIZE,
        callback=callback,  # type: ignore[arg-type]
    ):
        while True:
            chunk = audio_q.get()
            stream.accept_waveform(SAMPLE_RATE, chunk)
            while spotter.is_ready(stream):
                spotter.decode_stream(stream)
            result = spotter.get_result(stream).strip()
            if result:
                # Clears internal memory so one "Hey Kim" only triggers once
                spotter.reset_stream(stream)
                return result


def record_command(
    speech_threshold: float = 0.015,
    start_timeout_s: float = 4.0,
    silence_duration_s: float = 1.2,
    max_record_s: float = 12.0,
    pre_roll_s: float = 0.3,
) -> NDArray[np.float32] | None:
    """
    Records a spoken command after the chime and stops automatically on silence.
    Returns a 1D float32 array (16 kHz), or None if nobody spoke in time.
    """
    audio_q, callback = _make_audio_queue()

    pre_roll_chunks = max(1, int(pre_roll_s / CHUNK_SECONDS))
    max_wait_chunks = max(1, int(start_timeout_s / CHUNK_SECONDS))
    max_silent_chunks = max(1, int(silence_duration_s / CHUNK_SECONDS))
    max_record_chunks = max(1, int(max_record_s / CHUNK_SECONDS))

    # Keeps the last 0.3s so the start of your first word doesn't get clipped
    pre_roll: deque[NDArray[np.float32]] = deque(maxlen=pre_roll_chunks)
    recorded: list[NDArray[np.float32]] = []

    speech_started = False
    waited_chunks = 0
    silent_chunks = 0

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=BLOCK_SIZE,
        callback=callback,  # type: ignore[arg-type]
    ):
        while True:
            chunk = audio_q.get()
            volume = _rms(chunk)

            if not speech_started:
                pre_roll.append(chunk)
                waited_chunks += 1
                if volume >= speech_threshold:
                    speech_started = True
                    recorded.extend(pre_roll)
                    pre_roll.clear()
                    silent_chunks = 0
                elif waited_chunks >= max_wait_chunks:
                    return None
            else:
                recorded.append(chunk)
                if volume < speech_threshold:
                    silent_chunks += 1
                else:
                    silent_chunks = 0

                if (
                    silent_chunks >= max_silent_chunks
                    or len(recorded) >= max_record_chunks
                ):
                    break

    tail = np.zeros(int(SAMPLE_RATE * TAIL_SILENCE_SECONDS), dtype=np.float32)
    return np.concatenate([*recorded, tail])


def main() -> None:
    """Standalone test for wake detection and auto-stop loudness levels."""
    spotter = build_keyword_spotter()
    print("Wake-word model loaded cleanly.")
    try:
        while True:
            keyword = wait_for_wake_word(spotter)
            print(f"[WAKE] Detected '{keyword}' — speak a short command now...")
            play_chime()
            audio = record_command()
            if audio is None:
                print("[REC] No speech heard — going back to listening.\n")
            else:
                duration_s = len(audio) / SAMPLE_RATE
                peak_rms = max(
                    _rms(audio[i : i + BLOCK_SIZE])
                    for i in range(0, len(audio), BLOCK_SIZE)
                )
                print(
                    f"[REC] Captured {duration_s:.2f}s "
                    f"(loudest chunk RMS={peak_rms:.4f}).\n"
                )
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
