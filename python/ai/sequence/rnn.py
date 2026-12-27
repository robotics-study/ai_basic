"""Vanilla recurrent network that predicts the next character.

    h' = tanh(W x + U h + b)        scores = V h' + c
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ai.core import Params, softmax

Array = NDArray[np.float64]


def start(params: Params) -> Array:
    return np.zeros(params["b"].shape[0])


def step(params: Params, token: int, h: Array) -> tuple[Array, Array]:
    """Read one character. Return the scores for the next one and the new hidden state."""
    # Multiplying by a one-hot vector selects a column, so W x is a lookup.
    h = np.tanh(params["W"][:, token] + params["U"] @ h + params["b"])
    return params["V"] @ h + params["c"], h


def gradient_norms(params: Params, tokens: list[int], target: int) -> list[float]:
    """Norm of the gradient of the loss with respect to the hidden state at every time step.

    The loss is -log p(target) at the last step, and entry t is the norm of dL / d h_t.
    Going back one step multiplies the gradient by the same matrix U and by tanh' <= 1, so it
    usually shrinks geometrically.
    """
    h, states = start(params), []
    scores: Array = np.zeros(len(params["c"]))
    for token in tokens:
        scores, h = step(params, token, h)
        states.append(h)
    probs = softmax(scores)
    grad = params["V"].T @ (np.eye(len(probs))[target] - probs)
    out = []
    for h in reversed(states):
        out.append(float(np.linalg.norm(grad)))
        grad = params["U"].T @ ((1 - h * h) * grad)
    return out[::-1]
