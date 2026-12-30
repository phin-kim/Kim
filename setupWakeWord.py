from pathlib import Path

import sentencepiece as spm

MODEL_DIR = (
    Path(__file__).parent
    / "models"
    / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
)
TOKENS_PATH = MODEL_DIR / "tokens.txt"
BPE_PATH = MODEL_DIR / "bpe.model"
OUT_PATH = MODEL_DIR / "keywords.txt"

# (phrase to listen for, label returned in Python when triggered)
PHRASES: list[tuple[str, str]] = [
    ("HEY KIM", "HEY_KIM"),
]


def load_vocab(tokens_path: Path) -> set[str]:
    vocab: set[str] = set()
    for line in tokens_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if parts:
            vocab.add(parts[0])
    return vocab


def main() -> None:
    if not TOKENS_PATH.is_file() or not BPE_PATH.is_file():
        files = [p.name for p in MODEL_DIR.iterdir()] if MODEL_DIR.exists() else []
        raise FileNotFoundError(
            f"Expected tokens.txt and bpe.model inside {MODEL_DIR}. Found: {files}"
        )

    vocab = load_vocab(TOKENS_PATH)
    sp = spm.SentencePieceProcessor()
    sp.load(str(BPE_PATH))

    lines: list[str] = []
    for raw_phrase, label in PHRASES:
        # This model's tokens.txt is UPPERCASE (just like ▁HE Y ▁S I RI)
        text = raw_phrase.upper()
        pieces: list[str] = list(sp.encode(text, out_type=str))
        missing = [p for p in pieces if p not in vocab]
        if missing:
            raise ValueError(f"Tokens missing from tokens.txt for '{text}': {missing}")
        line = f"{' '.join(pieces)} @{label}"
        lines.append(line)
        print(f"Generated: {line}")

    OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
