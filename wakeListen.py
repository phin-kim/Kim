from __future__ import annotations

import logging
import queue
import re
from collections import deque
from collections.abc import Callable

import numpy as np
import sounddevice as sd
from numpy.typing import NDArray as nd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger(__name__)
SAMPLE_RATE = 16000
CHIME_SAMPLE_RATE = 44100
CHUNK_SECONDS = 0.1
BLOCK_SIZE = round(SAMPLE_RATE * CHUNK_SECONDS)
TAIL_SILENCE_SECONDS = 0.35

# Matches "Hey Kim" only at the start of an utterance (prevents mid-sentence triggers).
# Includes slight filler/STT variations like "um, hey kim" or "okay kim".
WAKE_PREFIX_RE = re.compile(
    r"^\s*(?:(?:uh|um|oh|yo|okay|ok)[,.\s]+)?"
    r"(?:hey|hi|a|okay|ok)[,.\s]+(?:kim|kym)\b[\s,.:;!?-]*",
    re.IGNORECASE,
)


# rms means root mean square it determines how loud a chunk of audio is
# lets read this from the inside out chunk = [0.5, -0.5, 0.1, -0.1]: np.square(chunk) = [0.25,0.25,0.01,0.01]
# take the average of that is 0.13 then the sqrt 0.36 we start by squaring as sound moves from + to - and an avg of that would seem like silence


def _rms(chunk: nd[np.float32]) -> float:
    return float(np.sqrt(np.mean(np.square(chunk))))


def _make_chime(sample_rate: int = CHIME_SAMPLE_RATE) -> nd[np.float32]:
    """Soft twotone chime  from  stow stepp 'Hey Kim' mode"""
    duration_s = 0.45
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
    chime = np.zeros_like(t)
    log.info(f"The 't' has this {t}")

    for start_s, freq, vol, decay in (
        (0.00, 587.33, 0.70, 11.0),
        (0.08, 880.00, 0.85, 9.0),
    ):
        mask = t >= start_s
        nt = t[mask] - start_s
        attack = np.minimum(nt / 0.008, 1.0)
        wave = np.sin(2 * np.pi * freq * nt) + 0.18 * np.sin(4 * np.pi * freq * nt)
        chime[mask] += vol * attack * np.exp(-decay * nt) * wave

    fade_n = int(sample_rate * 0.015)
    chime[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)
    peak = float(np.max(np.abs(chime)))
    if peak > 0:
        chime = chime / peak * 0.25
    return chime.astype(np.float32)


_CHIME_AUDIO = _make_chime()


def play_chime() -> None:
    sd.play(_CHIME_AUDIO, samplerate=CHIME_SAMPLE_RATE, blocking=True)


def calibrate_threshold(
    sample_s: float = 0.6, min_threshold: float = 0.012, max_threshold: float = 0.08
) -> float:
    """Samples ambient room noise once at startup to set voice trigger threshold"""
    frames = round(SAMPLE_RATE * sample_s)
    recording = sd.rec(frames, samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    log.info("recording shape %s", recording.shape)
    log.info(f"Recording length {len(recording)}")
    sd.wait()
    mono = recording[:, 0]
    log.info("Mono shape %s", mono.shape)
    log.info(f"Mono length {len(mono)}")
    # the [:,0] the part b4 the comma picks the rows and : means take all and the part after the comma means take the columns
    # in this example stereo = np.array([[0.1, 0.9],
    # [0.5, 0.8],
    # [-0.3, 0.7]])
    # stereo[:,0] means take everything  in the row section along the first column so it wold be [0.1,0.5,-0.3] returning a 1DArray
    # stereo[:,1] means take everything along al the rows, in the second column returning [0.9,0.8,0.7]
    # doing something like this stereo[1:,0] would return 0.5,-0.3 this means we are starting from the second row (indexes in arrays) along the first column returning if we want to pick only one we remove the colon  stereo[1,0] 0.5 hence my conclusion that stereo in this case is a 2d array

    chunk_rms = [
        _rms(mono[i : i + BLOCK_SIZE])
        for i in range(0, len(mono) - BLOCK_SIZE + 1, BLOCK_SIZE)
    ]
    noise_floor = float(np.median(chunk_rms)) if chunk_rms else 0.0
    if noise_floor < 0.0001:
        log.warning(
            f"Ambient mc RMS is {noise_floor:.6f}(looks silent)."
            "Check windows mic input ,mute key,or privacy settings",
        )
        threshold = min(max_threshold, max(min_threshold, noise_floor * 3.0))
        print(
            f"[MIC] Calibrated: ambient={noise_floor:.4f} -> threshold={threshold:.4f}",
            flush=True,
        )
    return threshold


def extract_wake_command(text: str) -> tuple[bool, str]:
    """Returns (triggered,command_after_wake_phrase) if triggered is true and command is empty,user said only 'Hey Kim'"""
    match = WAKE_PREFIX_RE.match(text)
    if match is None:
        return False, ""
    return True, text[match.end() :].strip()


def capture_utterance(
    speech_threshold: float,
    silence_duration_s: float = 0.85,
    min_speech_s: float = 0.25,
    max_record_s: float = 10.0,
    pre_roll_s: float = 0.45,
    start_timeout_s: float | None = None,
    on_speech_start: Callable[[], None] | None = None,
    # this means that i might give this function another function to run later when speech starts
    # Callable[[],None] means that this function takes no arguments([]) and it returns nothing (None)
) -> nd[np.float32] | None:
    """Listens continuously until a spoken phrase starts and ends on silence returns 1D 16Hx float 332 audio, or Non id start_timeout_s expires"""
    audio_q: queue.Queue[nd[np.float32]] = queue.Queue()

    def _callback(
        indata: nd[np.float32],
        frames: int,
        times_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        del frames, times_info, status
        audio_q.put(indata[:, 0].copy())

    pre_roll_chunks = max(1, round(pre_roll_s / CHUNK_SECONDS))
    max_silent_chunks = max(1, round(silence_duration_s / CHUNK_SECONDS))
    min_voiced_chunks = max(1, round(min_speech_s / CHUNK_SECONDS))
    max_record_chunks = max(1, round(max_record_s / CHUNK_SECONDS))
    max_wait_chunks = (
        None
        if start_timeout_s is None
        else max(1, round(start_timeout_s / CHUNK_SECONDS))
    )
    pre_roll: deque[nd[np.float32]] = deque(maxlen=pre_roll_chunks)
    recorded: list[nd[np.float32]] = []
    speech_started = False
    notified_start = False
    waited_chunks = 0
    voiced_chunks = 0
    silent_chunks = 0
    # sd.rec records for a period of time while input stream does it continuously
    # block size is how many frames we want each chunk  with one channel
    # if sample rte is 160000 and blocksize is 1600 16000+1600 = 0.1 seconds meaning the _callback runs about 10 times a second each time receiving 0.1 seconds
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=BLOCK_SIZE,
        callback=_callback,
    ):
        while True:
            chunk = audio_q.get()
            volume = _rms(chunk)
            if not speech_started:
                pre_roll.append(chunk)
                if max_wait_chunks is not None:
                    waited_chunks += 1
                    if waited_chunks >= max_wait_chunks:
                        return None
                if volume >= speech_threshold:
                    speech_started = True
                    recorded.extend(pre_roll)
                    pre_roll.clear()
                    voiced_chunks = 1
                    silent_chunks = 0
            else:
                recorded.append(chunk)
                if volume >= speech_threshold:
                    voiced_chunks += 1
                    silent_chunks = 0
                    if (
                        not notified_start
                        and voiced_chunks >= 2
                        and on_speech_start is not None
                    ):
                        on_speech_start()
                        notified_start = True
                else:
                    silent_chunks = 1
                if (
                    silent_chunks >= max_silent_chunks
                    or len(recorded) >= max_record_chunks
                ):
                    if voiced_chunks >= min_voiced_chunks:
                        break
                    # Short click/keystroke — reset silently without calling Whisper
                    speech_started = False
                    notified_start = False
                    recorded.clear()
                    pre_roll.clear()
                    voiced_chunks = 0
                    silent_chunks = 0
    tail = np.zeros(round(SAMPLE_RATE * TAIL_SILENCE_SECONDS), dtype=np.float32)
    return np.concatenate([*recorded, tail])
    # concatenate joins several arrays end to end into one
    # recorded =[[1,2],[3,4]]
    # tails  = [0,0]
    # [*recorded,tail] *recorded means take out whats inside recorded so [ [1, 2], [3, 4], [0, 0] ]
    # without the * it nests the first chunk into another array [ [[1, 2], [3, 4]], [0, 0] ] making t hard con concatenate to read
    # np.zeros makes an array full of zeros which in audio means silence say the sample rate is 16000 and tails silence seconds is 0.5 it would be 16000* 0.5 = 8000 zeros that is half a second of silence this is to tell the sst that we have had our last word
