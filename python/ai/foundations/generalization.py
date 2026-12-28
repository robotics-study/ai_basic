"""Linear regression on random features: ridge, minimum-norm and early-stopped solutions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ai.foundations.arm import examples
from ai.foundations.rng import Rng

Array = NDArray[np.float64]

FEATURE_SEED = 1_000_000             # keeps the features independent of the data
SMALL = 1e-10                        # relative size below which a singular value counts as zero


def random_units(p: int, rng: Rng) -> Array:
    """Weights and bias of p hidden units, one per row. A longer draw starts with a shorter one."""
    return rng.normals(3 * p).reshape(p, 3)


def features(x: Array, units: Array) -> Array:
    """Hidden layer with frozen random weights, divided by the square root of its width."""
    z = x @ units[:, :2].T + units[:, 2]
    return np.maximum(z, 0) / np.sqrt(len(units))


@dataclass
class Decomposition:
    u: Array                         # one column per singular value
    s: Array
    v: Array


def svd(a: Array) -> Decomposition:
    """One-sided Jacobi method: rotate pairs of rows until all rows are orthogonal."""
    if len(a) > a.shape[1]:
        d = svd(a.T)
        return Decomposition(d.v, d.s, d.u)
    rows, turn = a.copy(), np.eye(len(a))
    floor = 1e-28 * float((a**2).sum())      # rows this short are rounding errors
    for _ in range(60):
        moved = False
        for i in range(len(a) - 1):
            for j in range(i + 1, len(a)):
                p, q, r = rows[i] @ rows[i], rows[j] @ rows[j], rows[i] @ rows[j]
                if min(p, q) <= floor or abs(r) <= 1e-14 * np.sqrt(p * q):
                    continue
                moved = True
                zeta = (q - p) / (2 * r)
                t = (1 if zeta >= 0 else -1) / (abs(zeta) + np.hypot(1, zeta))
                c = 1 / np.sqrt(1 + t * t)
                for m in (rows, turn):
                    m[i], m[j] = c * m[i] - c * t * m[j], c * t * m[i] + c * m[j]
        if not moved:
            break
    s = np.sqrt((rows**2).sum(1))
    keep = s > SMALL * float(np.max(s, initial=0))
    return Decomposition(turn[keep].T, s[keep], (rows[keep] / s[keep, None]).T)


def ridge(s: Array, penalty: float) -> Array:
    """Share of each singular direction that the ridge solution keeps. 0 gives the minimum norm."""
    return s**2 / (s**2 + penalty)


def stopped(s: Array, steps: float) -> Array:
    """The same share after gradient descent from zero with learning rate 1 / max(s)^2."""
    return 1 - (1 - (s / np.max(s)) ** 2) ** steps


def solve(d: Decomposition, y: Array, kept: Array) -> Array:
    return d.v @ (kept / d.s * (d.u.T @ y))


@dataclass
class Problem:
    x: Array
    y: Array
    units: Array
    d: Decomposition                 # of the feature matrix of the training examples


def problem(seed: int, n: int, p: int, noise: float) -> Problem:
    x, y = examples(n, Rng(seed), noise)
    units = random_units(p, Rng(FEATURE_SEED + seed))
    return Problem(x, y[:, 0], units, svd(features(x, units)))


def errors(q: Problem, w: Array, x: Array, truth: Array) -> tuple[float, float]:
    """Mean squared error on the training examples and against the noise-free torque."""
    train = features(q.x, q.units) @ w - q.y
    test = features(x, q.units) @ w - truth
    return float((train**2).mean()), float((test**2).mean())


def bias_variance(predictions: Array, truth: Array) -> tuple[float, float]:
    """Squared bias and variance over the training sets, one per row, averaged over the inputs."""
    mean = predictions.mean(0)
    return float(((mean - truth) ** 2).mean()), float(((predictions - mean) ** 2).mean())
