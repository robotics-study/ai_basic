"""Linear regression and linear classification as maximum likelihood problems.

Examples are rows of X. A bias is the weight of a column of ones.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ai.core import softmax
from ai.foundations.mlp import logistic_loss

Array = NDArray[np.float64]


def least_squares(x: Array, y: Array) -> tuple[Array, float]:
    """Maximum likelihood weights and noise variance of y = X w + Gaussian noise."""
    w = np.linalg.solve(x.T @ x, x.T @ y)  # the normal equations
    return w, float(((y - x @ w) ** 2).mean())


def gaussian_nll(x: Array, y: Array, w: Array, variance: float) -> float:
    """Mean negative log-likelihood per example."""
    return float((0.5 * np.log(2 * np.pi * variance) + (y - x @ w) ** 2 / (2 * variance)).mean())


def softmax_objective(w: Array, x: Array, labels: NDArray[np.int64]) -> tuple[float, Array]:
    """Mean cross-entropy and its gradient. Row k of w holds the weights of class k."""
    scores = x @ w.T
    top = scores.max(1, keepdims=True)
    rows = np.arange(len(x))
    # Subtracting the largest score first keeps every exponential in (0, 1].
    normalizer = np.log(np.exp(scores - top).sum(1)) + top[:, 0]
    d = softmax(scores)
    d[rows, labels] -= 1  # p - onehot(label)
    return float((normalizer - scores[rows, labels]).mean()), d.T @ x / len(x)


def logistic_objective(w: Array, x: Array, y: Array, decay: float = 0) -> tuple[float, Array]:
    """Mean cross-entropy for labels 0 and 1 plus decay/2 |w|^2, and its gradient."""
    loss, d = logistic_loss(x @ w, y)
    return loss + 0.5 * decay * float((w * w).sum()), x.T @ d + decay * w


def logistic_hessian(w: Array, x: Array, decay: float = 0) -> Array:
    p = 1 / (1 + np.exp(-(x @ w)))
    return x.T @ (p * (1 - p) * x) / len(x) + decay * np.eye(x.shape[1])


def smoothness(x: Array, decay: float = 0) -> float:
    """Upper bound on the eigenvalues of the logistic Hessian, since p (1 - p) <= 1/4."""
    return float(np.linalg.eigvalsh(x.T @ x / len(x))[-1]) / 4 + decay


def descend(x: Array, y: Array, w: Array, rate: float, steps: int, decay: float = 0) -> Array:
    """Gradient descent on the logistic objective. Row t is (w after t steps, objective)."""
    path = []
    for _ in range(steps + 1):
        loss, grad = logistic_objective(w, x, y, decay)
        path.append([*w[:, 0], loss])
        w = w - rate * grad
    return np.array(path)


def accuracy(w: Array, x: Array, y: Array) -> float:
    return float(((x @ w > 0) == (y > 0.5)).mean())
