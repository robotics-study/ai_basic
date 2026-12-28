"""A small language model with the components of current large ones.

    RMSNorm                 x / rms(x) * g, without centering or bias
    rotary positions        queries and keys are rotated by an angle proportional to the position
    grouped-query attention several query heads share one key and value head
    SwiGLU                  down( silu(gate x) * (up x) )
    tied embeddings         the token table also produces the scores
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ai.core import Params, softmax

Array = NDArray[np.float64]


def norm(x: Array, gain: Array) -> Array:
    return x / np.sqrt(np.mean(x**2, -1, keepdims=True) + 1e-5) * gain


def rotate(x: Array, base: float = 10000.0) -> Array:
    """Rotate each pair of components (i, i + d/2) of row t by the angle t / base^(2i/d)."""
    n, half = x.shape[-2], x.shape[-1] // 2
    angle = np.arange(n)[:, None] / base ** (np.arange(half) / half)
    a, b = x[..., :half], x[..., half:]
    cos, sin = np.cos(angle), np.sin(angle)
    return np.concatenate([a * cos - b * sin, a * sin + b * cos], -1)


def attention(x: Array, p: Params, block: str, heads: int) -> tuple[Array, Array]:
    n, size = len(x), p[f"{block}.q"].shape[0] // heads
    q, k, v = ((x @ p[f"{block}.{m}"].T).reshape(n, -1, size).swapaxes(0, 1) for m in "qkv")
    q, k = rotate(q), rotate(k)
    share = heads // len(k)  # query heads per key-value head
    k, v = np.repeat(k, share, 0), np.repeat(v, share, 0)
    scores = q @ k.swapaxes(1, 2) / np.sqrt(size)
    scores[:, np.triu(np.ones((n, n), bool), 1)] = -np.inf
    weights = softmax(scores)
    return (weights @ v).swapaxes(0, 1).reshape(n, -1) @ p[f"{block}.o"].T, weights


def forward(p: Params, tokens: list[int], heads: int) -> dict[str, list[Array] | Array]:
    x = p["token"][tokens]
    stream: list[Array] = [x]
    weights: list[Array] = []
    while (block := f"b{len(weights)}") + ".q" in p:
        mixed, w = attention(norm(x, p[f"{block}.n1"]), p, block, heads)
        x = x + mixed
        z = norm(x, p[f"{block}.n2"])
        gate = z @ p[f"{block}.gate"].T
        x = x + (gate / (1 + np.exp(-gate)) * (z @ p[f"{block}.up"].T)) @ p[f"{block}.down"].T
        stream.append(x)
        weights.append(w)
    return {"scores": norm(x, p["n"]) @ p["token"].T, "weights": weights, "stream": stream}
