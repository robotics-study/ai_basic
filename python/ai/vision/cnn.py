"""A small convolutional network for 28x28 digits, with the backward pass written by hand.

    image 1x28x28 -> conv 8 -> ReLU -> pool -> conv 16 -> ReLU -> pool -> linear -> 10 scores
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ai.core import Params, softmax

Array = NDArray[np.float64]


def init_params(rng: np.random.Generator) -> Params:
    """He initialization keeps the variance of the activations steady under ReLU."""
    return {
        "conv1.w": rng.normal(0, np.sqrt(2 / 9), (8, 1, 3, 3)),
        "conv1.b": np.zeros(8),
        "conv2.w": rng.normal(0, np.sqrt(2 / (8 * 9)), (16, 8, 3, 3)),
        "conv2.b": np.zeros(16),
        "fc.w": rng.normal(0, np.sqrt(1 / 784), (784, 10)),
        "fc.b": np.zeros(10),
    }


def patches(x: Array, k: int) -> Array:
    """Every k x k window of a zero-padded batch: (n, h, w, channels * k * k)."""
    pad = k // 2
    padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (k, k), axis=(2, 3))
    n, c, h, w = x.shape
    return windows.transpose(0, 2, 3, 1, 4, 5).reshape(n, h, w, c * k * k)


def conv(x: Array, w: Array, b: Array) -> Array:
    out = patches(x, w.shape[-1]) @ w.reshape(len(w), -1).T + b
    return out.transpose(0, 3, 1, 2)


def conv_backward(x: Array, w: Array, grad: Array) -> tuple[Array, Array, Array]:
    """Gradients for the input, the kernel and the bias."""
    g = grad.transpose(0, 2, 3, 1)
    flat = g.reshape(-1, len(w))
    dw = (flat.T @ patches(x, w.shape[-1]).reshape(len(flat), -1)).reshape(w.shape)
    # The input gradient is a convolution with the kernel flipped and its channels swapped.
    dx = conv(grad, w.transpose(1, 0, 2, 3)[:, :, ::-1, ::-1], np.zeros(w.shape[1]))
    return dx, dw, flat.sum(0)


def pool(x: Array) -> Array:
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def pool_backward(x: Array, out: Array, grad: Array) -> Array:
    """Only the largest value of each 2x2 block receives the gradient; ties share it."""
    up = out.repeat(2, axis=2).repeat(2, axis=3)
    mask = (x == up).astype(float)
    count = pool_sum(mask).repeat(2, axis=2).repeat(2, axis=3)
    return mask / count * grad.repeat(2, axis=2).repeat(2, axis=3)


def pool_sum(x: Array) -> Array:
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).sum(axis=(3, 5))


def forward(params: Params, x: Array) -> dict[str, Array]:
    """Return every intermediate activation, which is what the 3D view draws."""
    conv1 = conv(x, params["conv1.w"], params["conv1.b"])
    relu1 = np.maximum(conv1, 0)
    pool1 = pool(relu1)
    conv2 = conv(pool1, params["conv2.w"], params["conv2.b"])
    relu2 = np.maximum(conv2, 0)
    pool2 = pool(relu2)
    scores = pool2.reshape(len(x), -1) @ params["fc.w"] + params["fc.b"]
    return {
        "input": x, "conv1": conv1, "relu1": relu1, "pool1": pool1, "conv2": conv2,
        "relu2": relu2, "pool2": pool2, "scores": scores,
        "probs": softmax(scores),
    }


def loss_and_grads(params: Params, x: Array, labels: NDArray[np.int64]) -> tuple[float, Params]:
    a = forward(params, x)
    n = len(x)
    picked = a["probs"][np.arange(n), labels]
    loss = float(-np.log(picked + 1e-300).mean())
    # Softmax followed by cross-entropy has this simple gradient on the scores.
    d = a["probs"].copy()
    d[np.arange(n), labels] -= 1
    d /= n
    grads = {"fc.w": a["pool2"].reshape(n, -1).T @ d, "fc.b": d.sum(0)}
    d = (d @ params["fc.w"].T).reshape(a["pool2"].shape)
    d = pool_backward(a["relu2"], a["pool2"], d) * (a["conv2"] > 0)
    d, grads["conv2.w"], grads["conv2.b"] = conv_backward(a["pool1"], params["conv2.w"], d)
    d = pool_backward(a["relu1"], a["pool1"], d) * (a["conv1"] > 0)
    _, grads["conv1.w"], grads["conv1.b"] = conv_backward(x, params["conv1.w"], d)
    return loss, grads
