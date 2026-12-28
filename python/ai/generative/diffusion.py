"""Diffusion with the variance-preserving process: marginals, exact scores, samplers, guidance.

Time runs from t = 0 (data) to t = 1 (noise). x_t = sqrt(ab) x_0 + sqrt(1 - ab) eps, ab = keep(t).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from ai.foundations.rng import Rng

Array = NDArray[np.float64]
Noise = Callable[[Array, float], Array]       # predicted noise for the points x at the time t

BETA = (0.1, 20.0)                            # rate of the noise at t = 0 and t = 1


def rate(t: float) -> float:
    """beta(t) of the forward equation dx = -beta x dt / 2 + sqrt(beta) dW."""
    return BETA[0] + (BETA[1] - BETA[0]) * t


def keep(t: float | Array) -> Array:
    """Share of the variance that comes from the data, exp(-integral of beta)."""
    return np.exp(-BETA[0] * np.asarray(t) - (BETA[1] - BETA[0]) * np.asarray(t) ** 2 / 2)


def diffuse(x0: Array, eps: Array, t: float | Array) -> Array:
    """The closed-form marginal: any noise level in one jump."""
    return np.sqrt(keep(t)) * x0 + np.sqrt(1 - keep(t)) * eps


def clean(x: Array, eps: Array, t: float) -> Array:
    """Estimate of the data from the noisy point and the predicted noise."""
    return (x - np.sqrt(1 - keep(t)) * eps) / np.sqrt(keep(t))


def guided(conditional: Array, unconditional: Array, w: float) -> Array:
    """Classifier-free guidance. w = 0 is the conditional model."""
    return (1 + w) * conditional - w * unconditional


def posterior_std(t: float, s: float) -> float:
    """Standard deviation of x_s given x_t and x_0 for s < t."""
    a, b = float(keep(t)), float(keep(s))
    return float(np.sqrt((1 - b) / (1 - a) * (1 - a / b)))


def bound_weight(t: float, s: float) -> float:
    """Factor of |eps - predicted eps|^2 in the term of the bound between the times s < t."""
    def ratio(u: float) -> float:
        return float(keep(u) / (1 - keep(u)))

    return (ratio(s) / ratio(t) - 1) / 2


def step(x: Array, eps: Array, t: float, s: float, eta: float, z: Array) -> Array:
    """One step of Song et al. from t to s < t. eta = 0 is DDIM, eta = 1 ancestral sampling."""
    sigma = eta * posterior_std(t, s)
    toward = np.sqrt(max(1 - float(keep(s)) - sigma**2, 0))
    return np.sqrt(keep(s)) * clean(x, eps, t) + toward * eps + sigma * z


def euler(x: Array, eps: Array, t: float, s: float) -> Array:
    """Euler step of the probability flow equation dx/dt = beta (eps / sqrt(1 - ab) - x) / 2."""
    return x + (s - t) * rate(t) * (eps / np.sqrt(1 - keep(t)) - x) / 2


def times(steps: int, last: float) -> Array:
    """Equally spaced times from 1 down to `last`."""
    return 1 + (last - 1) * np.arange(steps + 1) / steps


def sample(noise: Noise, x: Array, steps: int, eta: float, rng: Rng, last: float = 0
           ) -> list[Array]:
    """All states between the noise x at t = 1 and the sample at t = last."""
    path = [x]
    ts = times(steps, last)
    for t, s in zip(ts[:-1], ts[1:], strict=True):
        x = path[-1]
        z = rng.normals(x.size).reshape(x.shape) if eta > 0 else np.zeros_like(x)
        path.append(step(x, noise(x, t), t, s, eta, z))
    return path
