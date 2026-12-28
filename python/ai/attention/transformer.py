"""Decoder-only transformer that predicts the next character.

    x  = token embedding + position embedding
    x += O concat_h( softmax(Q_h K_h^T / sqrt(d_h) + mask) V_h )     attention, on norm(x)
    x += D relu(U x + b) + e                                         feed-forward, on norm(x)

Every row of x is one position. Rows only meet inside the attention.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ai.core import Params, softmax

Array = NDArray[np.float64]


def norm(x: Array, gain: Array, bias: Array) -> Array:
    """Layer normalization: each position gets zero mean and unit variance."""
    x = x - x.mean(-1, keepdims=True)
    return x / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-5) * gain + bias


def attention(x: Array, p: Params, block: str, heads: int, causal: bool = True,
              shared: int = 0) -> tuple[Array, Array]:
    """Return the mixed values and the weights, shaped (heads, reader, source).

    The first `shared` positions may be read by every position, also with the causal mask.
    """
    n, d = x.shape
    q, k, v = ((x @ p[f"{block}.{m}"].T).reshape(n, heads, -1).swapaxes(0, 1) for m in "qkv")
    scores = q @ k.swapaxes(1, 2) / np.sqrt(d // heads)
    if causal:
        # A position may not read the tokens that come after it.
        later = np.triu(np.ones((n, n), bool), 1)
        later[:, :shared] = False
        scores[:, later] = -np.inf
    weights = softmax(scores)
    return (weights @ v).swapaxes(0, 1).reshape(n, d) @ p[f"{block}.o"].T, weights


def stack(p: Params, x: Array, heads: int, prefix: str = "", causal: bool = True,
          shared: int = 0) -> tuple[list[Array], list[Array]]:
    """Run the blocks named prefix + "b0", "b1", ...

    Return the stream after each block and the attention weights.
    """
    stream: list[Array] = [x]
    weights: list[Array] = []
    while (block := f"{prefix}b{len(weights)}") + ".q" in p:
        z = norm(x, p[f"{block}.n1.g"], p[f"{block}.n1.b"])
        mixed, w = attention(z, p, block, heads, causal, shared)
        x = x + mixed
        z = norm(x, p[f"{block}.n2.g"], p[f"{block}.n2.b"])
        z = np.maximum(z @ p[f"{block}.up"].T + p[f"{block}.up.b"], 0)
        x = x + z @ p[f"{block}.down"].T + p[f"{block}.down.b"]
        stream.append(x)
        weights.append(w)
    return stream, weights


def forward(p: Params, tokens: list[int], heads: int) -> dict[str, list[Array] | Array]:
    """Return the scores at every position, with the weights and the stream after each block."""
    stream, weights = stack(p, p["token"][tokens] + p["position"][: len(tokens)], heads)
    scores = norm(stream[-1], p["n.g"], p["n.b"]) @ p["V"].T + p["c"]
    return {"scores": scores, "weights": weights, "stream": stream}
