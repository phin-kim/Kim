import os
import wave
from pathlib import Path

from dotenv import load_dotenv
from piper_tts import PiperVoice, SynthesisConfig

load_dotenv()
voice_path = Path(
    os.getenv("PIPER_VOICE", "voices/en_GB-northern_english_male-medium.onnx")
)
tts = PiperVoice.load(str(voice_path))

syn_config = SynthesisConfig(
    length_scale=1.0,  # try 0.92 - 0.95 for snappier pacing
    noise_scale=0.667,  # voice tone variation
    noise_w_scale=0.8,  # word-timing / rhythm variation
    sentence_silence=0.25,  # pause between sentences in one clip
    normalize_audio=True,
    volume=1.0,
)

sample = (
    "Hey Phin, I've checked your setup and everything is running smoothly now. "
    "Do you want me to open Notepad, or should we look at your files first?"
)

with wave.open("kim_sample.wav", "wb") as wav_file:
    tts.synthesize_wav(sample, wav_file, syn_config=syn_config)

print("Saved kim_sample.wav")
