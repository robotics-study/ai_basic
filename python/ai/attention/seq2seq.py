"""LSTM encoder and decoder joined by scaled dot-product attention.

    H   = encoder states, one per word
    q   = Wq s                 query, from the previous decoder state s
    K   = H Wk^T, V = H Wv^T   keys and values, from the encoder states
    a   = softmax(K q / sqrt(d))
    ctx = a V                  weighted sum of the values
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ai.core import Params, softmax
from ai.sequence.lstm import cell

Array = NDArray[np.float64]


def encode(params: Params, words: list[int]) -> tuple[Array, Array]:
    """Return the hidden state after every word, and the last cell state."""
    h = c = np.zeros(params["enc.U"].shape[1])
    states = []
    for word in words:
        h, c, _ = cell(params["enc.W"][:, word] + params["enc.U"] @ h + params["enc.b"], c)
        states.append(h)
    return np.array(states), c


def attend(params: Params, s: Array, states: Array) -> tuple[Array, Array]:
    """Return the attention weights over the words and the context vector."""
    keys, values = states @ params["Wk"].T, states @ params["Wv"].T
    weights = softmax(keys @ (params["Wq"] @ s) / np.sqrt(keys.shape[1]))
    return weights, weights @ values


def decode(params: Params, words: list[int], stop: int, limit: int = 40
           ) -> list[dict[str, Array]]:
    """Choose the most likely action at every step until the model chooses `stop`."""
    states, c = encode(params, words)
    s, last = states[-1], stop
    steps: list[dict[str, Array]] = []
    while len(steps) < limit and (not steps or last != stop):
        weights, context = attend(params, s, states)
        z = params["dec.W"][:, last] + params["dec.C"] @ context
        s, c, _ = cell(z + params["dec.U"] @ s + params["dec.b"], c)
        scores = params["V"] @ s + params["c"]
        last = int(np.argmax(scores))
        steps.append({"weights": weights, "context": context, "state": s, "scores": scores})
    return steps
