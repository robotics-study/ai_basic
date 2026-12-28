"""Median norm of the gradient of the loss with respect to the state at earlier time steps,
and the factors that decide how it decays: U and tanh' in the RNN, the forget gate in the LSTM.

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


def is_rnn(params: Params) -> bool:
    # An LSTM stacks four blocks in U and an RNN has only one.
    return params["U"].shape[0] == params["U"].shape[1]


def rnn_factors(params: Params, tokens: list[int]) -> dict[str, float]:
    """Largest singular value and eigenvalue modulus of U, and the mean of tanh' = 1 - h^2."""
    h, slopes = rnn.start(params), []
    for token in tokens:
        h = rnn.step(params, token, h)[1]
        slopes.append(1 - h * h)
    return {"singular": float(np.linalg.norm(params["U"], 2)),
            "eigenvalue": float(np.abs(np.linalg.eigvals(params["U"])).max()),
            "slope": float(np.mean(slopes))}


def forget_factors(params: Params, tokens: list[int]) -> dict[str, float]:
    """Mean of the forget gate, and the shares of its values below 0.1 and above 0.9."""
    state, gates = lstm.start(params), []
    for token in tokens:
        _, state, step = lstm.step(params, token, state)
        gates.append(step["forget"])
    f = np.array(gates)
    return {"mean": float(f.mean()), "below 0.1": float((f < 0.1).mean()),
            "above 0.9": float((f > 0.9).mean())}


def median_gradient_norms(params: Params, tokens: list[int], windows: int = 100,
                     length: int = 100) -> list[float]:
    """Medians over random windows, each divided by the norm at the last step."""
    module = rnn if is_rnn(params) else lstm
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
        factors = (rnn_factors if is_rnn(params) else forget_factors)(params, held_out[:10_000])
        print("  " + "  ".join(f"{k} {v:.3f}" for k, v in factors.items()))


if __name__ == "__main__":
    main(sys.argv[1:])
