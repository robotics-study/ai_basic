"""A U-Net that labels every pixel of a 64x64 image, with the losses and measures of the task.

    64x64: enc1 ------------------------------------> dec1 -> out
    32x32:    `-> enc2 ---------------------> dec2 --'
    16x16:           `-> enc3 ------> dec3 --'
    8x8:                    `-> mid --'

Downwards: max pooling. Upwards: transposed convolution with 2x2 kernels and stride 2.
Across: the maps of the encoder are concatenated, unless the weights have no room for them.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ai.core import Params, softmax
from ai.vision.cnn import pool
from ai.vision.conv import conv2d, conv_transpose2d

Array = NDArray[np.float64]
Labels = NDArray[np.int64]


def layer(p: Params, name: str, x: Array) -> Array:
    return np.maximum(conv2d(x, p[f"{name}.w"], p[f"{name}.b"]), 0)


def forward(p: Params, image: Array) -> dict[str, Array]:
    """Activations of every stage and the scores "out", without the batch dimension."""
    x = image[None]
    a: dict[str, Array] = {}
    for name in ("enc1", "enc2", "enc3", "mid"):
        x = layer(p, f"{name}.2", layer(p, f"{name}.1", pool(x) if a else x))
        a[name] = x
    for name, across in (("dec3", "enc3"), ("dec2", "enc2"), ("dec1", "enc1")):
        x = conv_transpose2d(x, p[f"{name}.up.w"], p[f"{name}.up.b"], stride=2)
        if p[f"{name}.w"].shape[1] > x.shape[1]:
            x = np.concatenate([x, a[across]], 1)
        a[name] = x = layer(p, name, x)
    a["out"] = conv2d(x, p["out.w"], p["out.b"])
    return {k: v[0] for k, v in a.items()}


def prompted(image: Array, row: int, col: int) -> Array:
    """The image with a fourth map that is 1 within two pixels of the selected point."""
    y, x = np.mgrid[0:image.shape[1], 0:image.shape[2]]
    return np.concatenate([image, ((y - row) ** 2 + (x - col) ** 2 <= 4)[None].astype(float)])


def cross_entropy(scores: Array, labels: Labels) -> tuple[float, Array]:
    """Mean over the pixels, and the derivative by the scores (classes, pixels)."""
    p = softmax(scores.T).T
    target = np.eye(len(scores))[labels].T
    n = labels.size
    return float(-np.log(np.sum(p * target, 0)).sum() / n), (p - target) / n


def dice_loss(p: Array, g: Array, smooth: float = 0) -> tuple[float, Array]:
    """1 - 2 sum(p g) / (sum p + sum g) for probabilities p, and the derivative by p."""
    top, bottom = 2 * np.sum(p * g) + smooth, np.sum(p) + np.sum(g) + smooth
    return float(1 - top / bottom), (top - 2 * g * bottom) / bottom**2


def confusion(truth: Labels, predicted: Labels, classes: int) -> Labels:
    """Entry (i, j): number of pixels of class i that were labeled j."""
    return np.bincount(classes * truth.ravel() + predicted.ravel(),
                       minlength=classes**2).reshape(classes, classes)


def class_iou(counts: Labels) -> Array:
    hits = np.diag(counts)
    return hits / np.maximum(counts.sum(0) + counts.sum(1) - hits, 1)


def components(m: NDArray[np.bool_]) -> Labels:
    """Number the regions of true pixels that are connected by their sides. 0 is outside."""
    out = np.zeros(m.shape, int)
    count = 0
    for start in zip(*np.nonzero(m), strict=True):
        if out[start]:
            continue
        count += 1
        out[start] = count
        stack = [start]
        while stack:
            r, c = stack.pop()
            for q in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= q[0] < m.shape[0] and 0 <= q[1] < m.shape[1] and m[q] and not out[q]:
                    out[q] = count
                    stack.append(q)
    return out
