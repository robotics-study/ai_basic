"""A class-conditional U-Net that predicts the noise in a 28x28 image.

    28x28: in -> down1 ------------------------------> up1 -> out
    14x14:          `-> down2 -------------> up2 --'
    7x7:                   `-> down3 -> mid --'

Every block is a residual block of two 3x3 convolutions. The embedding of the time and the class
scales and shifts its activations. The two long connections concatenate the maps of equal size.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ai.core import Params
from ai.vision.cnn import conv

Array = NDArray[np.float64]

GROUPS = 8
NO_CLASS = 10                 # row of the class table that stands for "no condition"
BLOCKS = ("down1", "down2", "down3", "mid", "up2", "up1")


def silu(x: Array) -> Array:
    return x / (1 + np.exp(-np.clip(x, -500, 500)))


def group_norm(x: Array, scale: Array, shift: Array) -> Array:
    """Each group of maps of one image gets mean 0 and variance 1, then each map its own scale."""
    n, c, h, w = x.shape
    flat = x.reshape(n, GROUPS, -1)
    flat = flat - flat.mean(-1, keepdims=True)
    flat = flat / np.sqrt((flat**2).mean(-1, keepdims=True) + 1e-5)
    return flat.reshape(n, c, h, w) * scale[:, None, None] + shift[:, None, None]


def time_features(t: Array, size: int) -> Array:
    """Sines and cosines of 1000 t at geometrically spaced frequencies between 1 and 1/10000."""
    half = size // 2
    angle = 1000 * t[:, None] * 10000 ** (-np.arange(half) / (half - 1))
    return np.concatenate([np.sin(angle), np.cos(angle)], 1)


def embed(p: Params, t: Array, label: NDArray[np.int64]) -> Array:
    return silu(time_features(t, p["time.w"].shape[1]) @ p["time.w"].T + p["time.b"]
                + p["class.w"][label])


def block(p: Params, name: str, x: Array, emb: Array) -> Array:
    h = silu(group_norm(x, p[f"{name}.n1.g"], p[f"{name}.n1.b"]))
    h = conv(h, p[f"{name}.c1.w"], p[f"{name}.c1.b"])
    scale, shift = np.split(emb @ p[f"{name}.e.w"].T + p[f"{name}.e.b"], 2, 1)
    h = group_norm(h, p[f"{name}.n2.g"], p[f"{name}.n2.b"])
    h = silu(h * (1 + scale[:, :, None, None]) + shift[:, :, None, None])
    h = conv(h, p[f"{name}.c2.w"], p[f"{name}.c2.b"])
    # A 1x1 convolution adapts the number of maps of the residual connection.
    skip = conv(x, p[f"{name}.s.w"], p[f"{name}.s.b"]) if f"{name}.s.w" in p else x
    return h + skip


def halve(x: Array) -> Array:
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).mean((3, 5))


def double(x: Array) -> Array:
    return x.repeat(2, axis=2).repeat(2, axis=3)


def forward(p: Params, x: Array, t: Array, label: NDArray[np.int64]) -> dict[str, Array]:
    """Activations of every block and the predicted noise "out", which has the shape of x."""
    emb = embed(p, t, label)
    a = {"in": conv(x, p["in.w"], p["in.b"])}
    a["down1"] = block(p, "down1", a["in"], emb)
    a["down2"] = block(p, "down2", halve(a["down1"]), emb)
    a["down3"] = block(p, "down3", halve(a["down2"]), emb)
    a["mid"] = block(p, "mid", a["down3"], emb)
    a["up2"] = block(p, "up2", np.concatenate([double(a["mid"]), a["down2"]], 1), emb)
    a["up1"] = block(p, "up1", np.concatenate([double(a["up2"]), a["down1"]], 1), emb)
    a["out"] = conv(silu(group_norm(a["up1"], p["out.n.g"], p["out.n.b"])), p["out.w"], p["out.b"])
    return a
