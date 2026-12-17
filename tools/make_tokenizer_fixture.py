"""Reference tokenization from the real Qwen tokenizer shipped with ComfyUI."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import safetensors_fixture as sf  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "reference" / "fixtures"
TOK_DIR = Path(r"C:\models\text_encoders\qwen25_tokenizer")

PROMPTS = [
    "a cat",
    "A cinematic portrait of a woman in Milan, 35mm photo.",
    "Hello, world! 123",
    "  leading spaces and   multiple   gaps  ",
    "multi\nline\nprompt",
]


def main() -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders

    vocab = json.loads((TOK_DIR / "vocab.json").read_text(encoding="utf-8"))
    tok = Tokenizer(models.BPE.from_file(str(TOK_DIR / "vocab.json"), str(TOK_DIR / "merges.txt")))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    ids = [tok.encode(p).ids for p in PROMPTS]
    print("vocab size:", len(vocab))
    for p, i in zip(PROMPTS, ids):
        print(f"  {p!r} -> {i}")

    flat = np.array([i for row in ids for i in row], dtype=np.int32)
    lengths = np.array([len(r) for r in ids], dtype=np.int32)
    text = np.frombuffer("\x00".join(PROMPTS).encode("utf-8"), dtype=np.uint8)
    sf.write(OUT / "tokenizer.safetensors", {
        "ids": ("I32", flat),
        "lengths": ("I32", lengths),
        "texts": ("U8", text),
    })
    print(f"wrote {OUT / 'tokenizer.safetensors'}")


if __name__ == "__main__":
    main()
