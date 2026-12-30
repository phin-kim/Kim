import io
import queue
import re
import threading
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd
from config import PIPER_VOICE_PATH, TAIL_SILENCE_SECONDS, load_syn_config
from piper_tts import PiperVoice


def clean_for_speech(text: str) -> str:
    # Remove code fences/backticks (keep inline code words)
    text = re.sub(r"```[\s\S]*?```", " code snippet ", text)
    text = text.replace("```", "")
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = text.replace("`", "")
    # Turn markdown links [label](url) into just the spoken label
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    # Strip headings, blockquotes, and list bullet symbols at line starts
    text = re.sub(r"^\s*#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*>\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*+•]\s+", "", text, flags=re.MULTILINE)
    # Strip '#' from inline hashtags so "#trending" speaks as "trending"
    text = re.sub(r"#(\w+)", r"\1", text)
    # Remove *, **, ***, ~~ and markdown underscores without breaking snake_case
    text = re.sub(r"\*{1,3}|~~", "", text)
    text = re.sub(r"(?<!\w)_+|_+(?!\w)", "", text)
    return re.sub(r"\s+", " ", text).strip()


class Speaker:
    def __init__(self, voice_path: Path = PIPER_VOICE_PATH) -> None:
        self._tts = PiperVoice.load(str(voice_path))
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while True:
            sentence = self._queue.get()
            try:
                if sentence is None:
                    return
                self.speak(sentence)
            finally:
                self._queue.task_done()

    def speak(self, text: str) -> None:
        cleaned = clean_for_speech(text)
        if not cleaned:
            return

        syn_config = load_syn_config()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            self._tts.synthesize_wav(cleaned, wav_file, syn_config=syn_config)

        buf.seek(0)
        with wave.open(buf, "rb") as wav_file:
            if wav_file.getnframes() == 0:
                return
            rate = wav_file.getframerate()
            pcm = np.frombuffer(
                wav_file.readframes(wav_file.getnframes()), dtype=np.int16
            )

        # Append trailing silence so Windows audio drivers don't clip the final syllable
        # and consecutive sentences have a natural breath pause.
        silence = np.zeros(int(rate * TAIL_SILENCE_SECONDS), dtype=np.int16)
        padded = np.concatenate([pcm, silence])
        sd.play(padded, samplerate=rate)
        sd.wait()

    def enqueue(self, sentence: str) -> None:
        self._queue.put(sentence)

    def wait(self) -> None:
        self._queue.join()

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=2.0)
