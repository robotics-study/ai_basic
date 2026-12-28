"""Flow matching: velocity fields of Gaussian paths, Euler integration and rectification.

Time runs from t = 0 (noise) to t = 1 (data). x_t = alpha(t) x1 + sigma(t) x0, x0 from N(0, I).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from ai.core import Params
from ai.foundations.mlp import Spec, backward, forward, init, squared_loss
from ai.foundations.optimization import Optimizer, State, schedule, step
from ai.foundations.rng import Rng
from ai.generative import diffusion
from ai.generative.planar import Kind, noise, posterior_mean

Array = NDArray[np.float64]
Velocity = Callable[[Array, float], Array]

NETWORK = Spec((3, 64, 64, 2), "tanh", 1)      # reads the two coordinates and the time


def linear(kind: Kind) -> Velocity:
    """E[x1 - x0 | x_t = x] of the straight path alpha = t, sigma = 1 - t."""
    return lambda x, t: (posterior_mean(kind, x, t, 1 - t) - x) / (1 - t)


def curved(kind: Kind) -> Velocity:
    """The probability flow equation of the diffusion page, with the time reversed."""
    def field(x: Array, t: float) -> Array:
        kept = float(diffusion.keep(1 - t))
        root = np.sqrt(1 - kept)
        return -diffusion.rate(1 - t) * (noise(kind, x, np.sqrt(kept), root) / root - x) / 2
    return field


def learned(params: Params) -> Velocity:
    return lambda x, t: forward(NETWORK, params, np.hstack([x, np.full((len(x), 1), t)])).z[-1]


def integrate(velocity: Velocity, x: Array, steps: int) -> list[Array]:
    """Euler steps of equal length. The velocity is never evaluated at t = 1."""
    path = [x]
    for n in range(steps):
        path.append(path[-1] + velocity(path[-1], n / steps) / steps)
    return path


def straightness(path: list[Array]) -> float:
    """Mean of |x(1) - x(0) - dx/dt|^2 over the points and the time. 0 for straight lines."""
    steps = np.diff(np.array(path), axis=0) * (len(path) - 1)
    return float(((path[-1] - path[0] - steps) ** 2).sum(-1).mean())


def train(x0: Array, x1: Array, steps: int, rng: Rng, batch: int = 256, lr: float = 5e-3) -> Params:
    """Regression of x1 - x0 on x_t and t for the given pairs."""
    params, state, opt = init(NETWORK, rng), State(), Optimizer("adam", lr)
    order: list[int] = []
    for n in range(steps):
        if len(order) < batch:
            order = rng.permutation(len(x0))
        rows, order = order[:batch], order[batch:]
        t = np.array([rng.uniform() for _ in range(batch)])[:, None]
        trace = forward(NETWORK, params, np.hstack([t * x1[rows] + (1 - t) * x0[rows], t]))
        _, d = squared_loss(trace.z[-1], x1[rows] - x0[rows])
        grads, _ = backward(NETWORK, params, trace, d)
        params = step(opt, params, grads, state, schedule("cosine", n, steps, 100))
    return params


def reflow(kind: Kind, pairs: int, steps: int, seed: int, fine: int = 200) -> Params:
    """Second rectified flow: the pairs are the ends of the trajectories of the first one."""
    rng = Rng(seed)
    x0 = rng.normals(2 * pairs).reshape(-1, 2)
    return train(x0, integrate(linear(kind), x0, fine)[-1], steps, rng)
