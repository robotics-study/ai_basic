"""Mixtures of isotropic Gaussians in the plane, for which every quantity has a closed form.

The points stand for the position at which a gripper closes above a table. If x = a x1 + s eps with
x1 from the mixture and standard Gaussian noise eps, the density of x and E[x1 | x] are exact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ai.foundations.rng import Rng

Array = NDArray[np.float64]
Kind = Literal["rim", "sides", "objects"]


@dataclass(frozen=True)
class Mixture:
    weight: tuple[float, ...]
    center: tuple[tuple[float, float], ...]
    spread: float                          # standard deviation of every component


def ring(count: int, radius: float) -> tuple[tuple[float, float], ...]:
    angle = 2 * np.pi * np.arange(count) / count
    return tuple((radius * float(np.cos(a)), radius * float(np.sin(a))) for a in angle)


MIXTURES: dict[Kind, Mixture] = {
    # Eight grasps on the rim of a bowl.
    "rim": Mixture((1 / 8,) * 8, ring(8, 1.3), 0.08),
    # Two handles of a pot.
    "sides": Mixture((0.5, 0.5), ((-1.2, 0.0), (1.2, 0.0)), 0.12),
    # Three objects that are chosen with different frequency.
    "objects": Mixture((0.5, 0.3, 0.2), ((-1.1, -0.6), (1.1, -0.8), (0.3, 1.2)), 0.16),
}


def draw(kind: Kind, n: int, rng: Rng) -> Array:
    m = MIXTURES[kind]
    edges = np.cumsum(m.weight)
    out = np.zeros((n, 2))
    for i in range(n):
        u = rng.uniform()
        k = min(int((u >= edges).sum()), len(edges) - 1)
        out[i] = np.array(m.center[k]) + m.spread * rng.normals(2)
    return out


def components(kind: Kind, x: Array, a: float, s: float) -> tuple[Array, Array]:
    """Logarithm of weight times density for every component, and the variance they share."""
    m = MIXTURES[kind]
    variance = np.array((a * m.spread) ** 2 + s**2)
    gap = ((x[:, None] - a * np.array(m.center)) ** 2).sum(-1)
    return np.log(m.weight) - gap / (2 * variance) - np.log(2 * np.pi * variance), variance


def density(kind: Kind, x: Array, a: float = 1, s: float = 0) -> Array:
    return np.exp(components(kind, x, a, s)[0]).sum(1)


def posterior_mean(kind: Kind, x: Array, a: float, s: float) -> Array:
    """E[x1 | a x1 + s eps = x]: the mean of each component, weighted by its responsibility."""
    m = MIXTURES[kind]
    logs, variance = components(kind, x, a, s)
    share = np.exp(logs - logs.max(1, keepdims=True))
    share /= share.sum(1, keepdims=True)
    pull = a * m.spread**2 / variance
    # The part that moves with x is the same for every component.
    return share @ np.array(m.center) * (1 - a * pull) + pull * x


def noise(kind: Kind, x: Array, a: float, s: float) -> Array:
    """E[eps | x], the prediction with the smallest squared error. The score is -noise / s."""
    return (x - a * posterior_mean(kind, x, a, s)) / s


def energy_distance(a: Array, b: Array) -> float:
    """2 E|A - B| - E|A - A'| - E|B - B'| of two samples. 0 only for equal distributions."""
    def mean(p: Array, q: Array) -> float:
        return float(np.sqrt(((p[:, None] - q[None]) ** 2).sum(-1)).mean())

    return 2 * mean(a, b) - mean(a, a) - mean(b, b)
