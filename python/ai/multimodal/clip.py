"""CLIP: an image encoder and a text encoder that map matching pairs to nearby unit vectors.

    image: 16 patches of 8x8 pixels -> linear -> [class token; patches] + position
           -> blocks -> class row
    text:  words + <end> + position -> causal blocks -> row of <end>
    similarity = exp(s) * cos(image embedding, text embedding)
"""

from __future__ import annotations

import numpy as np

from ai.attention.transformer import Array, norm, stack
from ai.core import Params
from ai.multimodal.scenes import INDEX, ids

PATCH = 8
HEADS = 4


def patches(image: Array) -> Array:
    """(3, 32, 32) -> (16, 192). Patches in reading order, each flattened as channel, row, col."""
    c, h, w = image.shape
    grid = image.reshape(c, h // PATCH, PATCH, w // PATCH, PATCH)
    return grid.transpose(1, 3, 0, 2, 4).reshape(-1, c * PATCH * PATCH)


def see(p: Params, image: Array) -> tuple[list[Array], list[Array]]:
    """The stream of the image encoder after each block, with the attention weights."""
    x = patches(image) @ p["v.patch"].T + p["v.patch.b"]
    x = np.vstack([p["v.cls"], x]) + p["v.position"]
    return stack(p, x, HEADS, "v.", causal=False)


def unit(x: Array) -> Array:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def embed_image(p: Params, image: Array) -> Array:
    stream, _ = see(p, image)
    return unit(norm(stream[-1][0], p["v.n.g"], p["v.n.b"]) @ p["v.proj"].T)


def read(p: Params, words: list[str]) -> tuple[list[Array], list[Array]]:
    tokens = [*ids(words), INDEX["<end>"]]
    return stack(p, p["t.token"][tokens] + p["t.position"][: len(tokens)], HEADS, "t.")


def embed_text(p: Params, words: list[str]) -> Array:
    stream, _ = read(p, words)
    return unit(norm(stream[-1][-1], p["t.n.g"], p["t.n.b"]) @ p["t.proj"].T)


def similarity(p: Params, image: Array, captions: list[list[str]]) -> Array:
    texts = np.array([embed_text(p, c) for c in captions])
    return float(np.exp(p["scale"][0])) * texts @ embed_image(p, image)
