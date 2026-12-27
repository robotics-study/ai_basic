"""Held-out loss of the language model, per token and per character, before and after int8.

    python -m ai.language.measure_llm <text file> <float32.bin> <int8.bin>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ai.core import Params, load_weights, softmax
from ai.language import llm
from ai.language.bpe import Tokenizer, clean


def loss(params: Params, tokens: list[int], length: int, windows: int) -> float:
    """Mean loss over every position of random windows, as in training."""
    rng = np.random.default_rng(0)
    out = []
    for i in rng.integers(len(tokens) - length - 1, size=windows):
        x = tokens[i : i + length + 1]
        p = softmax(np.asarray(llm.forward(params, x[:-1], 4)["scores"]))
        out.append(-np.mean(np.log(p[np.arange(length), x[1:]])))
    return float(np.mean(out))


def main(argv: list[str], windows: int = 200) -> None:
    text = Path(argv[0]).read_text()
    held_out = text[len(text) * 9 // 10 :]  # neither the vocabulary nor the model saw it
    print("weights", "bytes", "nats/token", "nats/char")
    for path in argv[1:]:
        params, about = load_weights(Path(path))
        merges = [(str(a), str(b)) for a, b in about["merges"]]  # type: ignore[attr-defined]
        tokens = Tokenizer(merges).encode(held_out)
        per_token = loss(params, tokens, int(str(about["context"])), windows)
        chars = len(clean(held_out).replace("<|endoftext|>", "")) / len(tokens)
        size = Path(path).stat().st_size
        print(Path(path).stem, size, f"{per_token:.4f}", f"{per_token / chars:.4f}", f"{chars:.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
