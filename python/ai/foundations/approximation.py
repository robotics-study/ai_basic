"""What a network of rectified linear units can represent, and what gradient descent finds."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ai.core import Params
from ai.foundations import mlp
from ai.foundations.points import Kind, sample
from ai.foundations.rng import Rng

Array = NDArray[np.float64]


@dataclass
class ReluSum:
    """bias + sum_i weights[i] max(0, x - knots[i]), one hidden layer with one input."""

    bias: float
    knots: Array
    weights: Array

    def __call__(self, x: Array) -> Array:
        return self.bias + np.maximum(x[..., None] - self.knots, 0) @ self.weights


def interpolate(f: Callable[[Array], Array], units: int) -> ReluSum:
    """The network with n units that equals f at the n + 1 points i/n of [0, 1]."""
    grid = np.linspace(0, 1, units + 1)
    values = f(grid)
    slopes = np.diff(values) * units
    # Each unit changes the slope at its knot by the difference of two neighboring slopes.
    return ReluSum(float(values[0]), grid[:-1], np.diff(slopes, prepend=0))


def sawtooth(depth: int) -> tuple[mlp.Spec, Params]:
    """depth hidden layers of 2 units that compute the tent map composed with itself.

    On [0, 1] the tent map is 2 max(0, x) - 4 max(0, x - 1/2): it rises from 0 to 1 and falls
    back to 0. The network has 2^depth linear pieces.
    """
    params: Params = {}
    for layer in range(1, depth + 1):
        row = [1.0] if layer == 1 else [2.0, -4.0]
        params[f"W{layer}"] = np.array([row, row])
        params[f"b{layer}"] = np.array([[0.0, -0.5]])
    params[f"W{depth + 1}"] = np.array([[2.0, -4.0]])
    params[f"b{depth + 1}"] = np.zeros((1, 1))
    return mlp.Spec((1, *[2] * depth, 1)), params


def most_regions(lines: int) -> int:
    """Largest number of regions into which this many lines divide the plane."""
    return 1 + lines + lines * (lines - 1) // 2


def patterns(spec: mlp.Spec, params: Params, x: Array) -> int:
    """Number of different sets of active units among the given inputs.

    The network is affine on every set of inputs that share a pattern.
    """
    trace = mlp.forward(spec, params, x)
    active = np.concatenate([z > 0 for z in trace.z[1:-1]], axis=1)
    return len(np.unique(active, axis=0))


@dataclass
class Run:
    params: Params
    losses: list[float]
    accuracy: float


def train(spec: mlp.Spec, kind: Kind, seed: int, rate: float, steps: int, points: int = 120
          ) -> Run:
    """Gradient descent on the mean cross-entropy of all points. The data use seed 1."""
    x, y = sample(kind, points, 1)
    params = mlp.init(spec, Rng(seed))
    losses = []
    for _ in range(steps):
        trace = mlp.forward(spec, params, x)
        loss, d = mlp.logistic_loss(trace.z[-1], y)
        losses.append(loss)
        grads, _ = mlp.backward(spec, params, trace, d)
        params = {k: v - rate * grads[k] for k, v in params.items()}
    out = mlp.forward(spec, params, x).z[-1]
    losses.append(mlp.logistic_loss(out, y)[0])
    return Run(params, losses, float(((out > 0) == (y > 0.5)).mean()))
