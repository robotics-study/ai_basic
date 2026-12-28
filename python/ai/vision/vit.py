"""Vision Transformer: an image is read as a sequence of patches.

    x      = [class token; W patch_1 + b; ...; W patch_N + b] + position
    x      = transformer blocks without a mask
    scores = V norm(row of the class token) + c
"""

from __future__ import annotations

import numpy as np

from ai.attention.transformer import Array, norm, stack
from ai.core import Params


def patches(image: Array, size: int) -> Array:
    """(c, h, w) -> (N, c * size * size). Reading order, each flattened as channel, row, column."""
    c, h, w = image.shape
    grid = image.reshape(c, h // size, size, w // size, size)
    return grid.transpose(1, 3, 0, 2, 4).reshape(-1, c * size * size)


def assemble(rows: Array, shape: tuple[int, int, int], size: int) -> Array:
    """The image of the given shape with these patches, the inverse of patches."""
    c, h, w = shape
    grid = rows.reshape(h // size, w // size, c, size, size)
    return grid.transpose(2, 0, 3, 1, 4).reshape(shape)


def encode(p: Params, image: Array, size: int, heads: int, prefix: str = ""
           ) -> tuple[list[Array], list[Array]]:
    """The stream after each block and the attention weights. Row 0 is the class token."""
    x = patches(image, size) @ p[f"{prefix}patch"].T + p[f"{prefix}patch.b"]
    x = np.vstack([p[f"{prefix}cls"], x]) + p[f"{prefix}position"]
    return stack(p, x, heads, prefix, causal=False)


def forward(p: Params, image: Array, size: int, heads: int
            ) -> tuple[Array, list[Array], list[Array]]:
    """The class scores, the stream after each block and the attention weights."""
    stream, weights = encode(p, image, size, heads)
    return p["V"] @ norm(stream[-1][0], p["n.g"], p["n.b"]) + p["c"], stream, weights


def permute_positions(p: Params, order: list[int]) -> Params:
    """Position i of the sequence receives the embedding that belonged to patch order[i]."""
    return {**p, "position": p["position"][[0, *(1 + i for i in order)]]}


def attention_cost(tokens: int, width: int, window: int | None = None) -> tuple[int, int]:
    """Multiplications of one attention layer: those of Q, K, V, O, and those among tokens.

    With a window, every token reads only the window * window tokens of its own window.
    """
    read = tokens if window is None else window * window
    return 4 * tokens * width**2, 2 * tokens * read * width
