"""Update rules for the parameters of a network, and the examples used to compare them."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ai.core import Params
from ai.foundations.rng import Rng

Array = NDArray[np.float64]
Kind = Literal["sgd", "momentum", "adam", "amsgrad", "adamw", "muon"]
Schedule = Literal["constant", "linear", "cosine"]

# Odd polynomial a x + b x^3 + c x^5 of Jordan et al. (2024), applied to every singular value.
NEWTON_SCHULZ = (3.4445, -4.7750, 2.0315)


@dataclass(frozen=True)
class Optimizer:
    kind: Kind
    lr: float
    beta1: float = 0.9               # also the momentum coefficient of "momentum" and "muon"
    beta2: float = 0.999
    epsilon: float = 1e-8
    decay: float = 0                 # an L2 penalty, except for "adamw" and "muon"
    correct: bool = True             # bias correction
    hidden: tuple[str, ...] = ()     # matrices that "muon" orthogonalizes; the rest use AdamW


@dataclass
class State:
    t: int = 0
    m: Params = field(default_factory=dict)
    v: Params = field(default_factory=dict)
    top: Params = field(default_factory=dict)    # largest v so far, for AMSGrad


def orthogonalize(m: Array, steps: int = 5) -> Array:
    """Newton-Schulz iteration: keeps the singular vectors and moves the singular values near 1."""
    a, b, c = NEWTON_SCHULZ
    x = m / (np.sqrt((m**2).sum()) + 1e-12)
    for _ in range(steps):
        # The Gram matrix of the shorter side is the smaller of the two equivalent choices.
        if len(x) <= x.shape[1]:
            gram = x @ x.T
            x = a * x + gram @ (b * x + c * (gram @ x))
        else:
            gram = x.T @ x
            x = a * x + (b * x + c * (x @ gram)) @ gram
    return x


def step(opt: Optimizer, params: Params, grads: Params, state: State, scale: float = 1) -> Params:
    """New parameters after one step. `state` is updated in place; `scale` is the schedule."""
    lr = opt.lr * scale
    state.t += 1
    out: Params = {}
    for k, theta in params.items():
        g = grads[k]
        apart = opt.kind in ("adamw", "muon")
        if opt.decay and not apart:
            g = g + opt.decay * theta
        if opt.kind == "sgd":
            out[k] = theta - lr * g
            continue
        zero = np.zeros_like(theta)
        if opt.kind == "momentum" or (opt.kind == "muon" and k in opt.hidden):
            m = state.m[k] = opt.beta1 * state.m.get(k, zero) + g
            if opt.kind == "momentum":
                out[k] = theta - lr * m
                continue
            # Nesterov momentum and the scale 0.2 sqrt(max(rows, columns)) of Liu et al. (2025).
            move = 0.2 * math.sqrt(max(theta.shape)) * orthogonalize(g + opt.beta1 * m)
            out[k] = theta * (1 - lr * opt.decay) - lr * move
            continue
        m = state.m[k] = opt.beta1 * state.m.get(k, zero) + (1 - opt.beta1) * g
        v = state.v[k] = opt.beta2 * state.v.get(k, zero) + (1 - opt.beta2) * g * g
        if opt.kind == "amsgrad":
            v = state.top[k] = np.maximum(state.top.get(k, zero), v)
        if opt.correct:
            m = m / (1 - opt.beta1**state.t)
            v = v / (1 - opt.beta2**state.t)
        shrink = 1 - lr * opt.decay if apart else 1
        out[k] = theta * shrink - lr * m / (np.sqrt(v) + opt.epsilon)
    return out


def schedule(kind: Schedule, t: int, total: int, warmup: int = 0) -> float:
    """Factor of the learning rate at step t = 0, ..., total - 1."""
    if t < warmup:
        return (t + 1) / warmup
    done = (t - warmup) / max(total - warmup, 1)
    if kind == "constant":
        return 1
    return 1 - done if kind == "linear" else 0.5 * (1 + math.cos(math.pi * done))


# Two-dimensional objectives ---------------------------------------------------------------

@dataclass(frozen=True)
class Surface:
    value: Callable[[float, float], float]
    gradient: Callable[[float, float], tuple[float, float]]


def quadratic(kappa: float) -> Surface:
    """Eigenvalues 1 / kappa and 1 along the axes."""
    return Surface(lambda x, y: 0.5 * (x * x / kappa + y * y), lambda x, y: (x / kappa, y))


# Curved valley with the minimum at (1, 1), after Rosenbrock, with a milder factor 5.
VALLEY = Surface(
    lambda x, y: 0.25 * ((1 - x) ** 2 + 5 * (y - x * x) ** 2),
    lambda x, y: (0.25 * (-2 * (1 - x) - 20 * x * (y - x * x)), 2.5 * (y - x * x)))

# Saddle point at the origin between the minima (-1, 0) and (1, 0).
SADDLE = Surface(
    lambda x, y: 0.25 * (x * x - 1) ** 2 + 0.5 * y * y,
    lambda x, y: (x * (x * x - 1), y))


def descend(opt: Optimizer, surface: Surface, start: tuple[float, float], steps: int,
            noise: float = 0, seed: int = 0) -> list[tuple[float, float]]:
    """Iterates, ended early if they leave the region |x| < 1000."""
    rng, state = Rng(seed), State()
    path = [start]
    while len(path) <= steps and max(abs(path[-1][0]), abs(path[-1][1])) < 1e3:
        g = np.array([surface.gradient(*path[-1])])
        if noise:
            g = g + noise * rng.normals(2)
        new = step(opt, {"x": np.array([path[-1]])}, {"x": g}, state)["x"][0]
        path.append((float(new[0]), float(new[1])))
    return path


def radius(eta: float, beta: float, curvature: float) -> float:
    """Largest modulus of the roots of r^2 - (1 + beta - eta curvature) r + beta."""
    half = (1 + beta - eta * curvature) / 2
    gap = half * half - beta
    return math.sqrt(beta) if gap < 0 else abs(half) + math.sqrt(gap)


def noise_floor(eta: float, beta: float, curvature: float, sigma: float) -> float:
    """Stationary variance of a parameter under heavy-ball steps with gradient noise sigma."""
    x = eta * curvature
    return eta**2 * sigma**2 * (1 + beta) / ((1 - beta) * x * (2 * (1 + beta) - x))


def online(opt: Optimizer, gradients: Callable[[int], float], start: float,
           steps: int) -> list[float]:
    """Iterates on the linear functions f_t(x) = gradients(t) x, projected to [-1, 1]."""
    state, xs = State(), [start]
    for t in range(1, steps + 1):
        new = step(opt, {"x": np.array([[xs[-1]]])}, {"x": np.array([[gradients(t)]])}, state)
        xs.append(min(max(float(new["x"][0, 0]), -1), 1))
    return xs
