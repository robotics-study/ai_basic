"""Loss on the next character when a model may read only the last k characters.

    python -m ai.attention.measure_context <text file> <lstm.bin> <transformer.bin>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ai.attention import transformer
from ai.core import Params, load_weights, softmax
from ai.sequence import lstm
from ai.sequence.train_chars import encode

LENGTHS = (5, 10, 20, 40, 80, 160)


def last_scores(params: Params, tokens: list[int], heads: int | None) -> np.ndarray:
    if heads:
        return np.asarray(transformer.forward(params, tokens, heads)["scores"])[-1]
    state = lstm.start(params)
    for token in tokens:
        scores, state, _ = lstm.step(params, token, state)
    return scores


def losses(params: Params, tokens: list[int], heads: int | None, windows: int = 2000
           ) -> list[float]:
    """Every length is scored on the same characters, so the columns are comparable."""
    ends = np.random.default_rng(0).integers(max(LENGTHS), len(tokens), size=windows)
    out = []
    for k in LENGTHS:
        probs = [softmax(last_scores(params, tokens[e - k : e], heads))[tokens[e]] for e in ends]
        out.append(float(-np.mean(np.log(probs))))
    return out


def main(argv: list[str], windows: int = 2000) -> None:
    tokens = encode(Path(argv[0]).read_text()).tolist()
    held_out = tokens[len(tokens) * 9 // 10 :]  # the part training never sees
    print("characters", *LENGTHS)
    for path in argv[1:]:
        params, about = load_weights(Path(path))
        heads = int(str(about["heads"])) if "heads" in about else None
        print(Path(path).stem, *(f"{v:.3f}" for v in losses(params, held_out, heads, windows)))


if __name__ == "__main__":
    main(sys.argv[1:])
