"""Convolution with stride, dilation and groups, and its adjoint, the transposed convolution."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def conv2d(x: Array, w: Array, b: Array | None = None, stride: int = 1, padding: int | None = None,
           dilation: int = 1, groups: int = 1) -> Array:
    """x: (batch, maps, height, width), w: (outputs, maps / groups, k, k). Default padding keeps
    the size at stride 1."""
    k = w.shape[-1]
    p = dilation * (k - 1) // 2 if padding is None else padding
    span = dilation * (k - 1) + 1
    padded = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (span, span), axis=(2, 3))
    windows = windows[:, :, ::stride, ::stride, ::dilation, ::dilation]
    pairs = zip(np.split(windows, groups, 1), np.split(w, groups), strict=True)
    parts = [np.tensordot(part, kernels, axes=((1, 4, 5), (1, 2, 3))) for part, kernels in pairs]
    out = np.concatenate(parts, -1).transpose(0, 3, 1, 2)
    return out if b is None else out + b[:, None, None]


def conv_transpose2d(y: Array, w: Array, b: Array | None = None, stride: int = 1,
                     padding: int = 0) -> Array:
    """Adjoint of conv2d with the same kernel: y has w.shape[0] maps, the result w.shape[1].

    Every input value adds a copy of its kernel to the output. The size is s (n - 1) + k - 2p.
    """
    n, _, rows, cols = y.shape
    k = w.shape[-1]
    out = np.zeros((n, w.shape[1], stride * (rows - 1) + k, stride * (cols - 1) + k))
    for u in range(k):
        for v in range(k):
            out[:, :, u:u + stride * rows:stride, v:v + stride * cols:stride] += np.einsum(
                "norc,oi->nirc", y, w[:, :, u, v])
    out = out[:, :, padding:out.shape[2] - padding, padding:out.shape[3] - padding]
    return out if b is None else out + b[:, None, None]


def conv_matrix(kernel: Array, size: int, stride: int = 1, padding: int = 0,
                dilation: int = 1) -> Array:
    """The matrix of a one-dimensional layer: row r holds the kernel at column s r - p."""
    k = len(kernel)
    rows = (size + 2 * padding - dilation * (k - 1) - 1) // stride + 1
    m = np.zeros((rows, size + 2 * padding))
    for r in range(rows):
        m[r, stride * r:stride * r + dilation * (k - 1) + 1:dilation] = kernel
    return m[:, padding:padding + size]
