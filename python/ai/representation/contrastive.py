"""Losses on pairs of embeddings, the InfoNCE bound, and the dynamics of a linear predictor.

The rows u[i] and v[i] are unit vectors of two views of image i.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ai.core import Params, softmax
from ai.foundations.rng import Rng
from ai.vision import cnn

Array = NDArray[np.float64]
Mode = Literal["both", "no stop-gradient", "no predictor"]


def info_nce(u: Array, v: Array, temperature: float) -> tuple[float, Array]:
    """Mean of -log p[i, i] with p = softmax(u v^T / temperature), and its gradient for u."""
    p = softmax(u @ v.T / temperature)
    n = len(u)
    loss = -float(np.log(np.diag(p)).mean())
    return loss, (p - np.eye(n)) @ v / (n * temperature)


def alignment(u: Array, v: Array) -> float:
    return float(((u - v) ** 2).sum(1).mean())


def uniformity(u: Array, t: float = 2) -> float:
    """log of the mean of exp(-t |u_i - u_j|^2) over i != j. Zero when all points agree."""
    squared = 2 - 2 * u @ u.T
    away = ~np.eye(len(u), dtype=bool)
    return float(np.log(np.exp(-t * squared[away]).mean()))


def many_negatives(u: Array, v: Array, temperature: float) -> tuple[float, float]:
    """The two terms of the limit of InfoNCE - log N, with the rows of v as the distribution."""
    scores = u @ v.T / temperature
    top = scores.max(1, keepdims=True)
    spread = top[:, 0] + np.log(np.exp(scores - top).mean(1))
    return -float((u * v).sum(1).mean()) / temperature, float(spread.mean())


def gaussian_bound(information: float, sizes: list[int], dims: int = 4, rows: int = 1024,
                   seed: int = 1) -> list[float]:
    """log N - InfoNCE for correlated Gaussian vectors x, y with the given mutual information.

    The critic is the exact log density ratio. Every batch holds N pairs, and `rows` pairs are
    used in total.
    """
    noise = np.array(Rng(seed).normals(2 * rows * dims)).reshape(2, rows, dims)
    rest = math.exp(-2 * information / dims)            # 1 - rho^2
    rho = math.sqrt(1 - rest)
    x, y = noise[0], rho * noise[0] + math.sqrt(rest) * noise[1]
    out = []
    for n in sizes:
        total = 0.0
        for i in range(0, rows, n):
            a, b = x[i : i + n, None], y[None, i : i + n]
            critic = (b**2 / 2 - (b - rho * a) ** 2 / (2 * rest)).sum(2)
            top = critic.max(1)
            log_sum = top + np.log(np.exp(critic - top[:, None]).sum(1))
            total += float((np.diag(critic) - log_sum).sum())
        out.append(math.log(n) + total / rows)
    return out


def predictor_flow(w: float, p: float, spread: float, decay: float, mode: Mode, steps: int,
                   dt: float = 0.05) -> list[tuple[float, float]]:
    """Gradient descent on (p w x1 - w x2)^2 / 2 for scalar views x1, x2 = x + noise.

    x has variance 1 and the noise variance `spread`. Returns (w, p) before every step.
    """
    a = 1 + spread
    path = [(w, p)]
    for _ in range(steps):
        dp = w * w * (p * a - 1)
        dw = p * w * (p * a - 1)
        if mode == "no stop-gradient":
            dw += w * (a - p)                           # the gradient through w x2
        keep = 1 - dt * decay
        w, p = keep * w - dt * dw, p if mode == "no predictor" else keep * p - dt * dp
        path.append((w, p))
    return path


def fixed_points(spread: float, decay: float) -> tuple[float, float] | None:
    """The unstable and the stable value of p > 0 with a stop-gradient, if they exist."""
    a = 1 + spread
    inside = 1 - 4 * decay * a
    if inside < 0:
        return None
    root = math.sqrt(inside)
    return (1 - root) / (2 * a), (1 + root) / (2 * a)


def embed(p: Params, image: Array) -> tuple[Array, Array]:
    """The representation h of a digit (28, 28) and its projection z on the unit sphere."""
    h = np.maximum(cnn.forward(p, image[None, None])["scores"][0], 0)
    z = p["g2"] @ np.maximum(p["g1"] @ h + p["g1.b"], 0) + p["g2.b"]
    return h, z / np.linalg.norm(z)
