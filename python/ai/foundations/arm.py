"""Gravity torque at the shoulder of a two-link arm, the function that the networks learn."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ai.foundations.rng import Rng

Array = NDArray[np.float64]

GRAVITY = 9.81
MASS = (2.0, 1.5)                    # kg, at the center of each link
LENGTH = (0.4, 0.3)                  # m


def torque(q: Array) -> Array:
    """Torque in N m for joint angles in rad, one pose per row; zero angles are horizontal."""
    upper = (0.5 * MASS[0] + MASS[1]) * LENGTH[0]
    lower = 0.5 * MASS[1] * LENGTH[1]
    return GRAVITY * (upper * np.cos(q[:, :1]) + lower * np.cos(q[:, :1] + q[:, 1:]))


LARGEST = float(torque(np.zeros((1, 2)))[0, 0])


def poses(n: int, rng: Rng) -> Array:
    """Joint angles, uniform in [-pi, pi)."""
    return np.array([rng.uniform() for _ in range(2 * n)]).reshape(n, 2) * 2 * np.pi - np.pi


def examples(n: int, rng: Rng, noise: float = 0) -> tuple[Array, Array]:
    """Inputs with variance 1 and torques divided by the largest one."""
    q = poses(n, rng)
    y = torque(q) / LARGEST
    if noise:
        y = y + noise * rng.normals(n)[:, None]
    return q * np.sqrt(3) / np.pi, y
