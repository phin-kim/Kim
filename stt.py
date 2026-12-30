import numpy as np
import sounddevice as sd
from config import SAMPLE_RATE, VOCAB_HINT, WHISPER_MODEL
from faster_whisper import WhisperModel


def record_until_enter(sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    input("\n[Press Enter to start speaking] ")
    print("Recording... (press Enter to stop)")
    frames: list[np.ndarray] = []

    def callback(indata, frame_count, time_info, status) -> None:
        frames.append(indata.copy())

    with sd.InputStream(
        samplerate=sample_rate, channels=1, dtype="float32", callback=callback
    ):
        input()

    if not frames:
        return np.array([], dtype=np.float32)

    return np.concatenate(frames, axis=0).flatten().astype(np.float32)


class Listener:
    def __init__(self, model_name: str = WHISPER_MODEL) -> None:
        self._model = WhisperModel(model_name, device="cpu", compute_type="int8")

    def transcribe(self, audio: np.ndarray) -> str:
        if audio.size == 0:
            return ""

        peak = float(np.max(np.abs(audio)))
        print(f"[mic peak: {peak:.2f}]")
        if peak < 0.05:
            return ""
        if 0.01 < peak < 0.7:
            audio = np.clip(audio * (0.9 / peak), -1.0, 1.0).astype(np.float32)

        segments, _ = self._model.transcribe(
            audio,
            beam_size=5,
            language="en",
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=True,
            initial_prompt=VOCAB_HINT,
        )
        return " ".join(seg.text.strip() for seg in segments).strip()
