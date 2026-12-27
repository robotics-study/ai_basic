"""Median norm of the gradient of the loss with respect to the state at earlier time steps.

    python -m ai.sequence.measure_gradient_norms <text file> <weights.bin> ...
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ai.core import Params, load_weights
from ai.sequence import lstm, rnn
from ai.sequence.train_chars import encode

DISTANCES = (5, 10, 20, 40, 80)


def median_gradient_norms(params: Params, tokens: list[int], windows: int = 100,
                     length: int = 100) -> list[float]:
    """Medians over random windows, each divided by the norm at the last step."""
    # An LSTM stacks four blocks in U and an RNN has only one.
    module = rnn if params["U"].shape[0] == params["U"].shape[1] else lstm
    rng = np.random.default_rng(0)
    rows = []
    for i in rng.integers(len(tokens) - length, size=windows):
        values = module.gradient_norms(params, tokens[i : i + length], tokens[i + length])
        rows.append([values[-1 - d] / values[-1] for d in DISTANCES])
    return [float(v) for v in np.median(rows, axis=0)]


def main(argv: list[str]) -> None:
    tokens = encode(Path(argv[0]).read_text()).tolist()
    held_out = tokens[len(tokens) * 9 // 10 :]  # the part train_chars never trains on
    print("distance", *DISTANCES)
    for path in argv[1:]:
        params, _ = load_weights(Path(path))
        print(Path(path).stem, *(f"{v:.2g}" for v in median_gradient_norms(params, held_out)))


if __name__ == "__main__":
    main(sys.argv[1:])
