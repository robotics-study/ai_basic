"""LSTM that predicts the next character.

    f, i, o = sigmoid(W x + U h + b)      three gates
    g       = tanh(W x + U h + b)         candidate content
    c'      = f * c + i * g               the cell is changed by addition
    h'      = o * tanh(c')
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ai.core import Params, softmax

Array = NDArray[np.float64]


def sigmoid(x: Array) -> Array:
    return 1 / (1 + np.exp(-x))


def start(params: Params) -> tuple[Array, Array]:
    n = params["U"].shape[1]
    return np.zeros(n), np.zeros(n)


def cell(z: Array, c: Array) -> tuple[Array, Array, dict[str, Array]]:
    """Apply the gates, given their stacked inputs z = W x + U h + b. Return h, c and the gates."""
    i, f, g, o = np.split(z, 4)
    gates = {"input": sigmoid(i), "forget": sigmoid(f), "output": sigmoid(o)}
    c = gates["forget"] * c + gates["input"] * np.tanh(g)
    return gates["output"] * np.tanh(c), c, gates


def step(params: Params, token: int, state: tuple[Array, Array]
         ) -> tuple[Array, tuple[Array, Array], dict[str, Array]]:
    """Read one character. Return the scores, the new (h, c) and the gate values."""
    h, c = state
    h, c, gates = cell(params["W"][:, token] + params["U"] @ h + params["b"], c)
    return params["V"] @ h + params["c"], (h, c), gates


def gradient_norms(params: Params, tokens: list[int], target: int) -> list[float]:
    """Norm of the gradient of -log p(target) with respect to the cell state c_t at every step t.

    Along the cell the gradient is multiplied by the forget gate and by nothing else, so it
    survives for as long as the network keeps that gate near one.
    """
    state, trace = start(params), []
    scores: Array = np.zeros(len(params["c"]))
    for token in tokens:
        before = state
        scores, state, gates = step(params, token, state)
        trace.append((before[1], state[1], gates))
    probs = softmax(scores)
    dh = params["V"].T @ (np.eye(len(probs))[target] - probs)
    dc = np.zeros_like(dh)
    out = []
    for old, new, gates in reversed(trace):
        i, f, o = gates["input"], gates["forget"], gates["output"]
        content = np.tanh(new)
        dc = dc + dh * o * (1 - content**2)
        out.append(float(np.linalg.norm(dc)))
        g = (new - f * old) / i
        back = np.concatenate([
            dc * g * i * (1 - i), dc * old * f * (1 - f),
            dc * i * (1 - g * g), dh * content * o * (1 - o),
        ])
        dh, dc = params["U"].T @ back, dc * f
    return out[::-1]
