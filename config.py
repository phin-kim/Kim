import os
from datetime import date
from pathlib import Path

from dotenv import dotenv_values, load_dotenv
from piper_tts import SynthesisConfig

ENV_PATH = Path(__file__).parent / ".env"
load_dotenv(ENV_PATH)


def _require_env(key: str) -> str:
    value = os.getenv(key)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {key}")
    return value


OLLAMA_URL = _require_env("OLLAMA_URL").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
PIPER_VOICE_PATH = Path(
    os.getenv("PIPER_VOICE", "voices/en_GB-northern_english_male-medium.onnx")
)
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small.en")

SAMPLE_RATE = 16000
TAIL_SILENCE_SECONDS = 0.35

VOCAB_HINT = (
    "Kim, Kimi, Ollama, VS Code, Word, Excel, Brave, Chrome, GitHub Desktop, "
    "Netflix, Loggy3, Loggy 3, Notepad, Calculator, Explorer,third,file,folder "
    "Desktop, Documents, Downloads, Phin."
)


TODAY = date.today().strftime("%B %d, %Y")
INITIAL_HISTORY: list[dict[str, object]] = [
    {
        "role": "system",
        "content": (
            f"Today's date is {TODAY} (year 2026). You are Kim, Phin's warm, direct local voice assistant. "
            "You have tools for Desktop, Documents, Downloads, window controls, live web search, "
            "and allowlisted apps (notepad, calculator, explorer, vscode, chrome, brave, word, "
            "excel, github desktop, netflix, loggy3). "
            "Always call the matching tool immediately when asked about local files, folders, "
            "apps, or windows—never say in plain text that you will check them or lack access. "
            "If trash_item asks for confirmation before recycling a folder or Desktop/Documents item, "
            "ask Phin briefly first and only call trash_item again with confirm=true after he agrees. "
            "When asked about live info, recent events, sports, news, prices, or facts you aren't "
            "sure about, call web_search with a short 3-6 word query. "
            "Never put today's month and day into web_search queries unless asked about today's news. "
            "Only state facts, ages, dates, and placements explicitly written in the search snippets. "
            "Reply in 1 to 3 short spoken English sentences with contractions, no markdown, "
            "URLs, result numbers, lists, asterisks, hashtags, or emojis, and no filler openers."
        ),
    }
]


def load_syn_config() -> SynthesisConfig:
    vals = dotenv_values(ENV_PATH)

    def get_float(key: str, default: float) -> float:
        raw = vals.get(key)
        try:
            return float(raw) if raw not in (None, "") else default
        except ValueError:
            return default

    return SynthesisConfig(
        sentence_silence=get_float("PIPER_SENTENCE_SILENCE", 0.25),
        length_scale=get_float("PIPER_LENGTH_SCALE", 0.95),
        noise_scale=get_float("PIPER_NOISE_SCALE", 0.82),
        noise_w_scale=get_float("PIPER_NOISE_W_SCALE", 0.85),
    )
